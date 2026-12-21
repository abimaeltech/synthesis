"""Atomic, rank-coordinated storage. Only open trusted local checkpoints."""

import os
import pickle
import random
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from .distributed import is_main, world_size
from .transformer import VOCAB

VERSION = 1


def _random_state(device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_random_state(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _atomic_write(path: Path, contents: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        with tmp.open("wb") as f:
            torch.save(contents, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_checkpoint(path: Path, contents: dict, device: torch.device) -> None:
    """All ranks contribute their RNG state and observe success or failure."""
    state = _random_state(device)
    states = [state] * world_size() if is_main() else None
    if world_size() > 1:
        dist.gather_object(state, states, dst=0)
    error = torch.zeros((), device=device)
    if is_main():
        try:
            _atomic_write(
                Path(path), {**contents, "version": VERSION, "vocab": VOCAB, "rng": states}
            )
        except Exception:
            error.fill_(1)
            raise
        finally:
            if world_size() > 1:
                dist.broadcast(error, src=0)
    else:
        dist.broadcast(error, src=0)
        if error.item():
            raise OSError("O processo principal falhou ao salvar o checkpoint")


def read_checkpoint(path: Path) -> dict:
    try:
        state = torch.load(path, weights_only=True, map_location="cpu")
    except (pickle.UnpicklingError, EOFError, RuntimeError, IndexError) as exc:
        raise ValueError("Checkpoint ilegível. Use um arquivo local íntegro do Synthesis") from exc
    if (
        not isinstance(state, dict)
        or state.get("version") != VERSION
        or state.get("vocab") != VOCAB
        or not {
            "metadata",
            "model",
            "optimizer",
            "sampler",
            "scaler",
            "rng",
            "cursor",
            "steps",
            "extra",
        }.issubset(state)
    ):
        raise ValueError("Formato ou vocabulário de checkpoint incompatível")
    return state
