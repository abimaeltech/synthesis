"""Byte-level language model and its exact next-token supervision contract."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

PAD, BOS, SEP, EOS = range(256, 260)
IGNORE = -100
VOCAB = {"encoding": "utf-8", "pad": PAD, "bos": BOS, "sep": SEP, "eos": EOS}
SIZE = EOS + 1


@dataclass(frozen=True)
class ModelConfig:
    context: int = 128
    width: int = 48
    heads: int = 4
    layers: int = 2
    batch_size: int = 16
    accumulation: int = 1
    learning_rate: float = 0.003
    precision: str = "auto"
    max_new_tokens: int = 16
    threads: int = 1

    def __post_init__(self) -> None:
        limits = {
            "context": 2048,
            "width": 1024,
            "heads": 32,
            "layers": 16,
            "batch_size": 512,
            "accumulation": 128,
            "max_new_tokens": 512,
            "threads": 128,
        }
        for name, maximum in limits.items():
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"model.{name} deve ser inteiro entre 1 e {maximum}")
        if self.width % self.heads:
            raise ValueError("model.width deve ser múltiplo de model.heads")
        if not 2 <= self.max_new_tokens <= self.context - 2:
            raise ValueError("Use model.max_new_tokens entre 2 e model.context menos 2")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate <= 1:
            raise ValueError("model.learning_rate deve ser positiva e no máximo 1")
        if self.precision not in ("auto", "fp32", "bf16", "fp16"):
            raise ValueError("Use model.precision auto, fp32, bf16 ou fp16")


def prefix(prompt: str, context: int) -> list[int]:
    if not prompt.strip():
        raise ValueError("O enunciado está vazio")
    ids = [BOS, *prompt.encode(), SEP]
    if len(ids) > context:
        raise ValueError("O enunciado excede model.context")
    return ids


@dataclass(frozen=True)
class Example:
    inputs: list[int]
    labels: list[int]
    tokens: int


def encode(prompt: str, answer: str, config: ModelConfig) -> Example:
    """The position of SEP predicts the first answer byte. No silent truncation."""
    if not answer.strip():
        raise ValueError("A resposta está vazia")
    start, target = prefix(prompt, config.context), list(answer.encode())
    if len(start) + len(target) > config.context:
        raise ValueError("A resposta seria truncada. Aumente model.context")
    if len(target) + 1 > config.max_new_tokens:
        raise ValueError("Aumente model.max_new_tokens para comportar a resposta e EOS")
    labels = [IGNORE] * (len(start) - 1) + target + [EOS]
    return Example(start + target, labels, len(target) + 1)


def batch(examples: list[Example], device: torch.device) -> tuple[Tensor, Tensor]:
    length = max(len(row.inputs) for row in examples)
    inputs = [row.inputs + [PAD] * (length - len(row.inputs)) for row in examples]
    labels = [row.labels + [IGNORE] * (length - len(row.labels)) for row in examples]
    return torch.tensor(inputs, device=device), torch.tensor(labels, device=device)


class Block(nn.Module):
    """Pre-norm causal self-attention. Right padding is always in the future."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        n, length, width = x.shape
        qkv = self.qkv(self.norm(x)).view(n, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(output.transpose(1, 2).reshape(n, length, width))
        return x + self.ffn(x)


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.token = nn.Embedding(SIZE, config.width, padding_idx=PAD)
        self.position = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.layers)))
        self.head = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, SIZE))

    def forward(self, ids: Tensor, positions: Tensor | None = None) -> Tensor:
        x = self.token(ids) + self.position.weight[: ids.shape[1]]
        x = self.blocks(x)
        if positions is not None:
            x = x[torch.arange(len(x), device=x.device), positions]
        return self.head(x)
