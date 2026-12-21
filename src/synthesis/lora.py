"""Optional one-device causal SFT with local safetensors weights and PEFT."""

import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .data import Record, read_records
from .io import digest, environment, read_yaml, save_json


@dataclass(frozen=True)
class SFTConfig:
    model_dir: str
    target_modules: list[str]
    device: str = "cuda"
    precision: str = "auto"
    rank: int = 8
    alpha: int = 16
    max_length: int = 256
    batch_size: int = 1
    gradient_accumulation: int = 8
    gradient_checkpointing: bool = True
    learning_rate: float = 0.0002
    epochs: int = 1
    max_steps: int = 100
    max_examples: int = 2048
    max_seconds: int = 1800
    checkpoint_every: int = 10
    seed: int = 42

    def __post_init__(self):
        if not isinstance(self.model_dir, str) or not self.model_dir.strip():
            raise ValueError("Forneça um diretório de modelo local")
        if self.device not in ("cpu", "cuda") or self.precision not in (
            "auto",
            "fp32",
            "fp16",
            "bf16",
        ):
            raise ValueError("Use cpu/cuda e precisão auto/fp32/fp16/bf16")
        if (
            not isinstance(self.target_modules, list)
            or not self.target_modules
            or any(not isinstance(t, str) or not t.strip() for t in self.target_modules)
        ):
            raise ValueError("Forneça uma lista de nomes de módulos para o LoRA")
        for key, high in (
            ("rank", 256),
            ("alpha", 1024),
            ("max_length", 8192),
            ("batch_size", 128),
            ("gradient_accumulation", 256),
            ("epochs", 100),
            ("max_steps", 1000000),
            ("max_examples", 1000000),
            ("max_seconds", 604800),
            ("checkpoint_every", 10000),
            ("seed", 2**31 - 1),
        ):
            v = getattr(self, key)
            if type(v) is not int or not (0 if key == "seed" else 1) <= v <= high:
                raise ValueError(f"Parâmetro LoRA inválido: {key}")
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing deve ser booleano")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate deve ser positivo e até 1")


def _dtype(cfg: SFTConfig) -> torch.dtype:
    if cfg.device == "cpu":
        if cfg.precision not in ("fp32", "auto"):
            raise ValueError("Para o teste LoRA em CPU use fp32")
        return torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError(
            "LoRA em CUDA requer GPU e PyTorch com CUDA. Use cpu para testes pequenos."
        )
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if cfg.precision == "bf16" and not bf16:
        raise ValueError("GPU sem suporte a BF16. Use auto ou fp32")
    return {
        "auto": torch.bfloat16 if bf16 else torch.float16,
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[cfg.precision]


def _encode(record: Record, tokenizer, limit: int) -> tuple[list[int], list[int]]:
    # Keep the prompt and target boundary explicit even for subword tokenizers.
    prompt = tokenizer.encode(record.prompt + "\n", add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        prompt.insert(0, tokenizer.bos_token_id)
    answer = tokenizer.encode(record.answer, add_special_tokens=False)
    if not prompt or not answer or tokenizer.eos_token_id is None:
        raise ValueError("SFT exige enunciado, resposta e EOS no tokenizador local")
    if getattr(tokenizer, "unk_token_id", None) in answer:
        raise ValueError("O tokenizador não representa a resposta. Escolha uma base compatível")
    answer.append(tokenizer.eos_token_id)
    if len(prompt) + len(answer) > limit:
        raise ValueError("Exemplo excede a janela. Amplie max_length ou remova o exemplo")
    return prompt + answer, [-100] * len(prompt) + answer


def _batch(examples, pad: int, device: str) -> dict[str, torch.Tensor]:
    width = max(len(ids) for ids, _ in examples)
    inputs, masks, targets = [], [], []
    for ids, labels in examples:
        n = width - len(ids)
        inputs.append(ids + [pad] * n)
        masks.append([1] * len(ids) + [0] * n)
        targets.append(labels + [-100] * n)
    return {
        k: torch.tensor(v, device=device)
        for k, v in (("input_ids", inputs), ("attention_mask", masks), ("labels", targets))
    }


def _checkpoint(path: Path, state: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _base_files(base: Path) -> dict[str, str]:
    if not (base / "config.json").is_file() or not any(base.glob("*.safetensors")):
        raise ValueError("Informe model_dir com config.json, tokenizador local e pesos safetensors")
    if (base / "adapter_config.json").exists():
        raise ValueError("Use o diretório do modelo base, sem adaptador")
    return {
        p.name: digest(p)
        for p in sorted(base.iterdir())
        if p.is_file() and p.suffix in {".json", ".safetensors", ".model", ".txt", ".tiktoken"}
    }


def _update(model, optimizer, scaler, group, cfg: SFTConfig, pad: int, dtype: torch.dtype):
    """Weight partial batches by target tokens and retry an FP16 overflow in place."""
    counts = [sum(t != -100 for t in target) for _, target in group]
    total = sum(counts)
    for _ in range(17):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=cfg.device)
        for i in range(0, len(group), cfg.batch_size):
            batch = _batch(group[i : i + cfg.batch_size], pad, cfg.device)
            fraction = sum(counts[i : i + cfg.batch_size]) / total
            with torch.autocast(cfg.device, dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**batch).loss * fraction
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
        value = loss_sum.item()
        if not math.isfinite(value):
            raise RuntimeError("Perda LoRA não finita. Tente fp32 ou reduza learning_rate")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            return value, total
    raise RuntimeError("Gradientes FP16 instáveis. Use fp32")


def run_lora(
    config: str | Path, input_path: str | Path, output: str | Path, *, resume: bool = False
) -> dict:
    """Fine-tune a local model, checkpointing only the adapter and training state."""
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise ValueError("O ajuste LoRA usa um único processo. Execute sem torchrun")
    try:
        cfg = SFTConfig(**read_yaml(Path(config)))
    except TypeError as exc:
        raise ValueError("Confira campos em configs/lora.yaml") from exc
    dtype = _dtype(cfg)
    out, base = Path(output), Path(cfg.model_dir)
    path = out / "state.pt"
    if resume and not path.exists():
        raise ValueError("Checkpoint LoRA ausente. Inicie sem --resume")
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError("Use --resume ou um diretório de saída vazio")
    records = read_records(Path(input_path))
    if not 1 <= len(records) <= cfg.max_examples or any(r.split != "train" for r in records):
        raise ValueError(f"Forneça de 1 a {cfg.max_examples} exemplos aprovados de treino")
    env = environment()
    identity = {
        "config": asdict(cfg),
        "data_sha256": digest(Path(input_path)),
        "base_sha256": _base_files(base),
        "trainer_sha256": digest(Path(__file__)),
        "dtype": str(dtype),
        "dependencies": env["dependencies"],
    }
    state = torch.load(path, map_location="cpu", weights_only=True) if resume else None
    if resume and (not isinstance(state, dict) or state.get("identity") != identity):
        raise ValueError(
            "Checkpoint LoRA incompatível com dados, modelo, dependências ou configuração"
        )
    try:
        from peft import (
            LoraConfig,
            get_peft_model,
            get_peft_model_state_dict,
            set_peft_model_state_dict,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('Instale os opcionais com python -m pip install -e ".[lora]"') from exc

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    local = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(base, **local)
    net = AutoModelForCausalLM.from_pretrained(base, **local, use_safetensors=True, dtype=dtype)
    limit = min(cfg.max_length, getattr(net.config, "max_position_embeddings", cfg.max_length))
    examples = [_encode(r, tokenizer, limit) for r in records]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    net.config.use_cache = False
    if cfg.gradient_checkpointing:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=cfg.rank, lora_alpha=cfg.alpha, target_modules=cfg.target_modules
    )
    model = get_peft_model(net, lora).to(cfg.device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    step, tokens, last_loss = 0, 0, None
    if state is not None:
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if cfg.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        step, tokens, last_loss = state["step"], state["tokens"], state["loss"]
    out.mkdir(parents=True, exist_ok=True)
    save_json(
        out / "manifest.json",
        {**identity, "environment": env, "trainable": sum(p.numel() for p in params)},
    )
    effective = cfg.batch_size * cfg.gradient_accumulation
    steps_per_epoch = (len(examples) + effective - 1) // effective
    total_steps = min(cfg.max_steps, cfg.epochs * steps_per_epoch)
    start = time.monotonic()
    order = []
    while step < total_steps:
        epoch, offset = divmod(step, steps_per_epoch)
        if offset == 0 or not order:
            rng = torch.Generator().manual_seed(cfg.seed + epoch)
            order = torch.randperm(len(examples), generator=rng).tolist()
        indices = order[offset * effective : (offset + 1) * effective]
        group = [examples[i] for i in indices]
        last_loss, total = _update(model, optimizer, scaler, group, cfg, pad, dtype)
        tokens += total
        step += 1
        expired = time.monotonic() - start >= cfg.max_seconds
        if step % cfg.checkpoint_every == 0 or step == total_steps or expired:
            _checkpoint(
                path,
                {
                    "identity": identity,
                    "adapter": get_peft_model_state_dict(model, save_embedding_layers=False),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if cfg.device == "cuda" else None,
                    "step": step,
                    "tokens": tokens,
                    "loss": last_loss,
                },
            )
        if expired and step < total_steps:
            raise RuntimeError("Tempo de treino esgotado. Continue com --resume")
    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(out / "adapter")
    result = {
        "steps": step,
        "supervised_tokens": tokens,
        "last_loss": last_loss,
        "precision": str(dtype),
    }
    save_json(out / "results.json", result)
    return result
