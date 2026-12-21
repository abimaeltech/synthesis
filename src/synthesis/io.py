"""Local artifacts, safe configuration loading and provenance."""

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment() -> dict:
    import torch

    source = Path(__file__).resolve().parent
    repo = source.parents[1]
    revision = None
    dirty = None
    if (repo / ".git").exists():
        try:

            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL, timeout=4
                ).strip()

            revision = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain", "--", "src", "pyproject.toml"))
        except (OSError, subprocess.SubprocessError):
            pass
    deps = {}
    for name in (
        "torch",
        "PyYAML",
        "numpy",
        "transformers",
        "peft",
        "accelerate",
        "safetensors",
        "synthesis-research",
    ):
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cuda": torch.version.cuda,
        "dependencies": deps,
        "git_revision": revision,
        "dirty": dirty,
        "source_sha256": {p.name: digest(p) for p in sorted(source.glob("*.py"))},
    }


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(node.value) != len(mapping) or any(not isinstance(k, str) for k in mapping):
            raise ValueError("Use chaves de texto únicas no YAML.")
        return mapping


def read_yaml(path: Path) -> dict:
    if path.stat().st_size > 131072:
        raise ValueError("YAML excede 128 KiB.")
    try:
        data = yaml.load(path.read_text(encoding="utf8"), Loader=_StrictLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("YAML inválido. Confira chaves, tipos e indentação.") from exc
    if not isinstance(data, dict):
        raise ValueError("O YAML deve conter um mapeamento.")
    return data
