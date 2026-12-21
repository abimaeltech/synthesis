"""Reference training, decoding and category-level evaluation on CPU, CUDA and DDP."""

import math
import random
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Protocol, Self

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .checkpoint import read_checkpoint, restore_random_state, save_checkpoint
from .distributed import (
    barrier,
    device_for,
    initialize,
    is_main,
    precision_for,
    rank,
    shutdown,
    world_size,
)
from .records import Record, digest, metric
from .transformer import (
    BOS,
    EOS,
    IGNORE,
    PAD,
    Example,
    ModelConfig,
    Transformer,
    batch,
    encode,
    prefix,
)

__all__ = [
    "Engine",
    "Evaluator",
    "ModelConfig",
    "Trainer",
    "barrier",
    "initialize",
    "is_main",
    "rank",
    "shutdown",
    "world_size",
]


class Trainer(Protocol):
    def train(self, records: Sequence[Record], token_budget: int) -> dict[str, int | float]: ...


class Evaluator(Protocol):
    def evaluate(self, records: Sequence[Record]) -> dict[str, dict[str, int | float]]: ...


@dataclass
class _Cursor:
    """Every rank reconstructs the same global order, then consumes its own shard."""

    fingerprint: str
    budget: int
    order: list[int] = field(default_factory=list)
    offset: int = 0
    steps: int = 0
    tokens: int = 0
    input_tokens: int = 0
    total_loss: float = 0
    elapsed_s: float = 0.0

    def draw(self, rows: list[Example], rng: random.Random, size: int) -> list[Example]:
        chosen = []
        remaining = self.budget - self.tokens
        while remaining > 0 and len(chosen) < size:
            if self.offset == len(self.order):
                self.order = list(range(len(rows)))
                rng.shuffle(self.order)
                self.offset = 0
            row = rows[self.order[self.offset]]
            self.offset += 1
            if row.tokens > remaining:
                # Only the last example of the whole stage can have a partial loss mask.
                end = len(row.inputs) - row.tokens + remaining
                row = Example(row.inputs[:end], row.labels[:end], remaining)
            chosen.append(row)
            remaining -= row.tokens
        return chosen


class Engine:
    def __init__(self, config: ModelConfig, seed: int = 42, profile: str = "cpu"):
        self.config, self.seed, self.profile = config, seed, profile
        self.device = device_for(profile)
        self.precision = precision_for(self.device, config.precision)
        torch.set_num_threads(config.threads)
        random.seed(seed)
        torch.manual_seed(seed)
        self.sampler = random.Random(seed)
        self.model = Transformer(config).to(self.device)
        self.parameters_count = sum(p.numel() for p in self.model.parameters())
        self.network: nn.Module = self.model
        if profile == "cluster":
            devices = [self.device.index] if self.device.type == "cuda" else None
            self.network = DDP(self.model, device_ids=devices, broadcast_buffers=False)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")
        self.steps = 0
        self.cursor: _Cursor | None = None

    def _autocast(self):
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)

    def _update(self, examples: list[Example], tokens: int) -> float:
        # Retry the identical microbatches after scaler backoff. Retry attempts
        # do not update weights or advance the sampler.
        for _ in range(17):
            loss = self._attempt_update(examples, tokens)
            if loss is not None:
                return loss
        raise RuntimeError("Gradientes FP16 instáveis. Use fp32")

    def _attempt_update(self, examples: list[Example], tokens: int) -> float | None:
        """DDP averages gradients. Scale summed local NLL by world size / global tokens."""
        stride = self.config.batch_size * world_size()
        total = torch.zeros((), device=self.device)
        self.optimizer.zero_grad(set_to_none=True)
        for pos in range(0, len(examples), stride):
            local = examples[pos + rank() : pos + stride : world_size()]
            # Even a rank without final targets participates in the same reduction.
            x, y = batch(local or [Example([BOS], [IGNORE], 0)], self.device)
            defer = isinstance(self.network, DDP) and pos + stride < len(examples)
            with self.network.no_sync() if defer else nullcontext():
                with self._autocast():
                    logits = self.network(x)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
                total += loss.detach()
                self.scaler.scale(loss * (world_size() / tokens)).backward()
        if world_size() > 1:
            dist.all_reduce(total)
        value = total.item()
        if not math.isfinite(value):
            raise RuntimeError("Perda não finita. Reduza a taxa de aprendizado ou use fp32")
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=not self.scaler.is_enabled()
        )
        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return None if self.scaler.get_scale() < old_scale else value

    def train(
        self,
        records: Sequence[Record],
        token_budget: int,
        *,
        checkpoint: Path | None = None,
        extra: dict | None = None,
        save_every: int = 0,
        deadline: float | None = None,
    ) -> dict[str, int | float]:
        """Spend a stage's budget, or complete its exact remainder after loading a checkpoint."""
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("Defina orçamento de tokens positivo")
        if type(save_every) is not int or save_every < 0:
            raise ValueError("save_every deve ser inteiro não negativo")
        if not records or any(r.split != "train" or r.status != "approved" for r in records):
            raise ValueError("Forneça apenas exemplos de treino aprovados")
        rows = [encode(r.prompt, r.answer, self.config) for r in records]
        fingerprint = digest([r.to_dict() for r in records])
        if self.cursor is None:
            self.cursor = _Cursor(fingerprint, token_budget)
        cursor = self.cursor
        if cursor.budget != token_budget or cursor.fingerprint != fingerprint:
            raise ValueError("Dados, ordem ou orçamento incompatíveis com a retomada")
        self.network.train()
        size = self.config.batch_size * self.config.accumulation * world_size()
        while cursor.tokens < token_budget:
            if deadline is not None and self._expired(deadline):
                if checkpoint is not None:
                    self.save(checkpoint, extra)
                raise TimeoutError(
                    "Limite de tempo do treino atingido. Use synthesis resume --run PASTA"
                )
            started = time.monotonic()
            chosen = cursor.draw(rows, self.sampler, size)
            tokens = sum(row.tokens for row in chosen)
            cursor.total_loss += self._update(chosen, tokens)
            cursor.elapsed_s += time.monotonic() - started
            cursor.tokens += tokens
            cursor.input_tokens += sum(len(row.inputs) for row in chosen)
            cursor.steps += 1
            self.steps += 1
            if checkpoint is not None and (
                cursor.tokens == token_budget or (save_every and cursor.steps % save_every == 0)
            ):
                self.save(checkpoint, extra)
        # Checkpoint still records completion until caller commits the next orchestration phase.
        self.cursor = None
        return {
            "tokens": cursor.tokens,
            "input_tokens": cursor.input_tokens,
            "loss": cursor.total_loss / cursor.tokens,
            "steps": cursor.steps,
            "train_s": cursor.elapsed_s,
        }

    def check_deadline(self, deadline: float) -> None:
        """Cooperative timeout at stage boundaries shared by all ranks."""
        if self._expired(deadline):
            raise TimeoutError("Prazo da execução atingido. Use synthesis resume --run PASTA.")

    def _expired(self, deadline: float) -> bool:
        expired = time.monotonic() >= deadline
        if world_size() == 1:
            return expired
        flag = torch.tensor(int(expired), device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    @torch.no_grad()
    def _generate(self, prompts: list[str]) -> list[str]:
        """Greedy batch decoding with independent lengths and stopping positions."""
        self.model.eval()
        sequences = [prefix(prompt, self.config.context) for prompt in prompts]
        starts = [len(seq) for seq in sequences]
        active = list(range(len(prompts)))
        for _ in range(self.config.max_new_tokens):
            lengths = [len(sequences[i]) for i in active]
            width = max(lengths)
            padded = [sequences[i] + [PAD] * (width - len(sequences[i])) for i in active]
            x = torch.tensor(padded, device=self.device)
            positions = torch.tensor(lengths, device=self.device) - 1
            with self._autocast():
                ids = self.model(x, positions).argmax(-1).tolist()
            ongoing = []
            for i, token in zip(active, ids, strict=True):
                if token != EOS:
                    sequences[i].append(token)
                    if len(sequences[i]) <= self.config.context:
                        ongoing.append(i)
            active = ongoing
            if not active:
                break
        # Invalid bytes and unexpected special symbols cannot silently disappear.
        return [
            bytes(t if t <= 255 else 255 for t in seq[start:]).decode(errors="replace")
            for seq, start in zip(sequences, starts, strict=True)
        ]

    def predict(self, prompt: str) -> str:
        return self._generate([prompt])[0]

    @torch.no_grad()
    def evaluate(self, records: Sequence[Record]) -> dict[str, dict[str, int | float]]:
        """Separate teacher-forced NLL from exact matches on generated answers."""
        if not records:
            raise ValueError("Forneça exemplos para avaliação")
        self.model.eval()
        keys = sorted({row.category for row in records})
        totals = {key: [0, 0, 0.0, 0] for key in keys}
        local = records[rank() :: world_size()]
        for offset in range(0, len(local), self.config.batch_size):
            chunk = local[offset : offset + self.config.batch_size]
            encoded = [encode(r.prompt, r.answer, self.config) for r in chunk]
            x, y = batch(encoded, self.device)
            with self._autocast():
                logits = self.model(x)
                losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").sum(1)
            predictions = self._generate([r.prompt for r in chunk])
            for row, item, nll, prediction in zip(
                chunk, encoded, losses.tolist(), predictions, strict=True
            ):
                entry = totals[row.category]
                entry[0] += 1
                entry[1] += int(metric(row, prediction))
                entry[2] += nll
                entry[3] += item.tokens
        counts = torch.tensor(list(totals.values()), dtype=torch.float64, device=self.device)
        if world_size() > 1:
            dist.all_reduce(counts)
        return {
            key: {
                "n": int(n),
                "correct": int(correct),
                "loss": loss / tokens,
                "tokens": int(tokens),
            }
            for key, (n, correct, loss, tokens) in zip(keys, counts.tolist(), strict=True)
        }

    def _metadata(self) -> dict:
        return {
            "config": asdict(self.config),
            "seed": self.seed,
            "profile": self.profile,
            "world_size": world_size(),
            "device": self.device.type,
            "precision": self.precision,
        }

    def save(self, path: Path, extra: dict | None = None) -> None:
        save_checkpoint(
            path,
            {
                "metadata": self._metadata(),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "steps": self.steps,
                "sampler": self.sampler.getstate(),
                "cursor": asdict(self.cursor) if self.cursor else None,
                "extra": extra or {},
            },
            self.device,
        )

    def load(self, path: Path) -> dict:
        state = read_checkpoint(path)
        if state["metadata"] != self._metadata():
            raise ValueError("Configuração, semente ou topologia incompatível com o checkpoint")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.sampler.setstate(state["sampler"])
        self.cursor = _Cursor(**state["cursor"]) if state["cursor"] else None
        self.steps = state["steps"]
        restore_random_state(state["rng"][rank()], self.device)
        return state["extra"]

    @classmethod
    def from_checkpoint(cls, path: Path) -> Self:
        """Portable CPU inference, deliberately distinct from training resumption."""
        state = read_checkpoint(path)
        metadata = state["metadata"]
        config = replace(ModelConfig(**metadata["config"]), precision="fp32")
        engine = cls(config, metadata["seed"], "cpu")
        engine.model.load_state_dict(state["model"])
        engine.model.eval()
        engine.steps = state["steps"]
        return engine
