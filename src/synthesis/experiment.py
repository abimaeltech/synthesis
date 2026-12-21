"""Paired experiment. A round ends only after both policies have spent the same budget."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import torch

from .config import POLICIES, Config
from .data import CATEGORIES, Record, generate, novel_variant, read_records, write_records
from .io import digest, environment, save_json
from .model import Engine, barrier, initialize, is_main, shutdown, world_size
from .records import digest as fingerprint
from .report import render, summarize
from .sampling import POLICIES as SAMPLERS
from .sampling import allocate, replay_indices
from .storage import save_dataset


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def _counts(size: int) -> dict[str, int]:
    return dict.fromkeys(CATEGORIES, size)


def _dataset(
    path: Path, cfg: Config, split: str, seed: int, counts: dict, seen: list[Record] | None = None
) -> tuple[list[Record], dict]:
    """Commit one dataset on rank zero. Readers see only a completed generation."""
    approved, info = path / "approved.jsonl", path / "stats.json"
    key = fingerprint(
        [split, seed, counts, [r.id for r in seen or ()], cfg.threshold, cfg.max_attempts]
    )
    if is_main() and not info.exists():
        start = monotonic()
        rows, rejected, stats = generate(
            counts,
            split,
            seed,
            seen=seen or [],
            threshold=cfg.threshold,
            max_attempts=cfg.max_attempts,
        )
        stats.update(
            seconds=monotonic() - start, plan=key, content=fingerprint([r.to_dict() for r in rows])
        )
        save_dataset(path, rows, rejected, stats)
    barrier()
    stats = _read(info)
    if stats["deficit"]:
        raise ValueError(
            f"Déficit em {path}: {stats['deficit']}. Aumente max_attempts ou reduza a amostra em outra execução."
        )
    rows = read_records(approved)
    if stats["plan"] != key or stats["content"] != fingerprint([r.to_dict() for r in rows]):
        raise ValueError(f"Dados ou plano de geração incompatíveis em {path}.")
    return rows, stats


def _stage(
    engine: Engine,
    cfg: Config,
    path: Path,
    parent: Path | None,
    training: list[Record],
    validation: list[Record],
    budget: int,
    index: int,
    deadline: float,
) -> dict:
    """A completed stage supersedes its in-progress optimizer and sampler checkpoint."""
    final, progress = path / "end.pt", path / "progress.pt"

    def finish(metrics):
        # The checkpoint is the source of truth even if a crash interrupted the
        # independent metrics write or removal of a stale sampler cursor.
        if is_main():
            save_json(path / "metrics.json", metrics)
            progress.unlink(missing_ok=True)
        barrier()
        return metrics

    metadata = {
        "round": index,
        "config": cfg.to_dict(),
        "parent": digest(parent) if parent else None,
        "budget": budget,
        "data": fingerprint([r.to_dict() for r in training]),
        "validation_data": fingerprint([r.to_dict() for r in validation]),
    }
    if final.exists() or progress.exists():
        saved = engine.load(final if final.exists() else progress)
        if saved["stage"] != metadata:
            raise ValueError(f"Dados, configuração ou checkpoint anterior incompatível em {path}.")
        if final.exists():
            return finish(saved["metrics"])
    elif parent:
        engine.load(parent)
    metrics = engine.train(
        training,
        budget,
        checkpoint=progress,
        extra={"stage": metadata},
        save_every=cfg.save_every,
        deadline=deadline,
    )
    metrics.update(round=index, budget=budget)
    if validation:
        start = monotonic()
        metrics["validation"] = summarize(engine.evaluate(validation))
        metrics["validation_s"] = monotonic() - start
    engine.save(final, {"stage": metadata, "metrics": metrics})
    finish(metrics)
    engine.check_deadline(deadline)
    return metrics


@dataclass
class _Arm:
    directory: Path
    history: list[Record]
    stages: list[dict]
    last: Path
    best: Path
    selected: int = 0

    def update(self, stage: dict, checkpoint: Path):
        def score(row):
            return row["validation"]["macro"], -row["validation"]["loss"]

        if score(stage) > score(self.stages[self.selected]):
            self.best, self.selected = checkpoint, len(self.stages)
        self.last = checkpoint
        self.stages.append(stage)

    def summary(self, planned: int) -> dict:
        def total(key):
            return sum(s[key] for s in self.stages)

        stats = [s["generation"] for s in self.stages]
        rejected = sum(g["rejected"] for g in stats)
        return {
            "selected_round": self.selected,
            "selected_tokens": sum(s["tokens"] for s in self.stages[: self.selected + 1]),
            "stages": self.stages,
            "tokens": total("tokens"),
            "input_tokens": total("input_tokens"),
            "budget": planned,
            "deviation": total("tokens") - planned,
            "train_s": total("train_s"),
            "validation_s": total("validation_s"),
            "generation_s": sum(g["seconds"] for g in stats),
            "rejection_rate": rejected / sum(g["accepted"] + g["rejected"] for g in stats),
        }


def _advance(
    engine: Engine,
    cfg: Config,
    policy: str,
    arm: _Arm,
    validation: list[Record],
    seed: int,
    index: int,
    deadline: float,
):
    engine.check_deadline(deadline)
    path = arm.directory / f"round-{index:03d}"
    probs = SAMPLERS[policy](arm.stages[-1]["validation"]["groups"], cfg.uniform_mix)
    # Separate (seed, round) streams. Using seed + round would reuse entire
    # candidate pools across consecutive research seeds.
    stream = int(fingerprint(["round", seed, index])[:15], 16)
    counts = allocate(probs, cfg.new_per_round, stream)
    fresh, stats = _dataset(path, cfg, "train", stream, counts, arm.history)
    replay = [arm.history[i] for i in replay_indices(arm.history, len(fresh), cfg.replay, stream)]
    stage = _stage(
        engine, cfg, path, arm.last, fresh + replay, validation, cfg.round_tokens, index, deadline
    )
    stage.update(
        generation=stats, probabilities=probs, stream_seed=stream, replay_ids=[r.id for r in replay]
    )
    arm.history.extend(fresh)
    arm.update(stage, path / "end.pt")
    if is_main():
        save_json(
            path / "sampling.json",
            {
                "probabilities": probs,
                "requested": counts,
                "approved": stats["approved"],
                "replay_ids": stage["replay_ids"],
            },
        )


def _frozen(
    engine: Engine, checkpoint: Path, test: list[Record], novel: list[Record], deadline: float
) -> dict:
    engine.load(checkpoint)
    start = monotonic()
    scores = {}
    for name, records in (("test", test), ("novel", novel)):
        engine.check_deadline(deadline)
        scores[name] = summarize(engine.evaluate(records))
    engine.check_deadline(deadline)
    return {**scores, "test_s": monotonic() - start}


def _rss_mib():
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value / (1024**2 if sys.platform == "darwin" else 1024), 2)
    except ImportError:
        return None


def run_seed(path: Path, cfg: Config, seed: int, compare: bool, deadline: float) -> dict:
    warm, ws = _dataset(path / "warmup", cfg, "train", seed, _counts(cfg.warm_per_group))
    validation, vs = _dataset(
        path / "validation", cfg, "validation", seed, _counts(cfg.validation_per_group)
    )
    engine = Engine(cfg.model, seed, cfg.profile)
    initial, warmed = path / "initial.pt", path / "warmup" / "end.pt"
    if not initial.exists():
        engine.save(initial, {"config": cfg.to_dict(), "round": -1})
    first = _stage(
        engine, cfg, path / "warmup", initial, warm, validation, cfg.warm_tokens, 0, deadline
    )
    first["generation"] = ws
    policies = POLICIES if compare else (cfg.policy,)
    arms = {p: _Arm(path / p, list(warm), [first], warmed, warmed) for p in policies}
    stop = "orçamento"
    for index in range(1, cfg.rounds + 1):
        for name, arm in arms.items():
            _advance(engine, cfg, name, arm, validation, seed, index, deadline)
        if cfg.patience and all(index - a.selected >= cfg.patience for a in arms.values()):
            stop = "estagnação conjunta"
            break

    # Materialize the frozen checkpoints before creating or reading either test format.
    frozen = {}
    for name, arm in arms.items():
        target = (arm.directory if compare else path) / "best.pt"
        metadata = engine.load(arm.best)
        engine.save(target, {**metadata, "policy": name, "selected_round": arm.selected})
        frozen[name] = target
    test, ts = _dataset(path / "test", cfg, "test", seed, _counts(cfg.test_per_group))
    novel = [novel_variant(r) for r in test]
    if is_main():
        write_records(path / "test" / "novel.jsonl", novel)
    baseline = _frozen(engine, initial, test, novel, deadline)
    planned = cfg.warm_tokens + cfg.rounds * cfg.round_tokens
    results = {}
    for name, arm in arms.items():
        scores = _frozen(engine, frozen[name], test, novel, deadline)
        results[name] = {
            **arm.summary(planned),
            **scores,
            "gain_pp": 100 * (scores["test"]["macro"] - baseline["test"]["macro"]),
        }
    return {
        "seed": seed,
        "initial": baseline,
        "policies": results,
        "stop": stop,
        "heldout_generation": {"validation": vs, "test": ts},
        "parameters": engine.parameters_count,
        "context": cfg.model.context,
        "precision": engine.precision,
        "device": engine.device.type,
        "peak_rss_mib": _rss_mib(),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if engine.device.type == "cuda"
        else None,
    }


def _train_only(root: Path, cfg: Config, deadline: float) -> dict:
    records = read_records(root / "train.jsonl")
    engine = Engine(cfg.model, cfg.seeds[0], cfg.profile)
    stats = _stage(engine, cfg, root, None, records, [], cfg.warm_tokens, 0, deadline)
    engine.save(root / "best.pt", {"config": cfg.to_dict(), "round": 0, "metrics": stats})
    return stats


def execute(
    root: Path, mode: str, config: Config | None = None, source: Path | None = None
) -> dict:
    """Run or resume a saved job. Under torchrun every rank uses the same shared directory."""
    job_path = root / "job.json"
    resume = mode == "resume"
    if resume:
        job = _read(job_path)
        expected = {"mode", "config", "environment", "train_hash", "world_size"}
        if (
            not isinstance(job, dict)
            or job.keys() != expected
            or not isinstance(job["config"], dict)
        ):
            raise ValueError("Arquivo job.json incompleto ou inválido.")
        mode = job["mode"]
        saved = Config.parse(job["config"])
        if config and saved != config:
            raise ValueError("A configuração deve ser idêntica à original para retomar.")
        config = saved
    if not config or mode not in ("train", "demo", "compare"):
        raise ValueError("Informe configuração e modo válidos.")
    if mode != "compare" and len(config.seeds) != 1:
        raise ValueError("Para várias sementes use compare ou escolha uma com --seed.")
    initialize(config.profile)
    try:
        if is_main() and not resume:
            if root.exists() and any(root.iterdir()):
                raise ValueError("Saída ocupada. Use resume --run ou escolha uma nova pasta.")
            root.mkdir(parents=True, exist_ok=True)
            if mode == "train":
                if source is None:
                    raise ValueError("Forneça o caminho JSONL de treino.")
                rows = read_records(source)
                if not rows or any(r.split != "train" for r in rows):
                    raise ValueError("Treino requer dados aprovados da partição train.")
                write_records(root / "train.jsonl", rows)
            save_json(
                job_path,
                {
                    "mode": mode,
                    "config": config.to_dict(),
                    "world_size": world_size(),
                    "environment": environment(),
                    "train_hash": digest(root / "train.jsonl") if mode == "train" else None,
                },
            )
        barrier()
        job = _read(job_path)
        if job["world_size"] != world_size() or job["config"] != config.to_dict():
            raise ValueError("Topologia ou configuração incompatível.")
        if mode == "train" and digest(root / "train.jsonl") != job["train_hash"]:
            raise ValueError("Os dados de treino mudaram desde a execução original.")
        if resume:
            runtime = environment()
            for key in ("source_sha256", "dependencies", "python"):
                if job["environment"][key] != runtime[key]:
                    raise ValueError(f"Restaure a versão original para retomar ({key}).")
        deadline = monotonic() + config.max_seconds
        if mode == "train":
            result = _train_only(root, config, deadline)
        else:
            runs = [
                run_seed(
                    root / f"seed-{s}" if mode == "compare" else root,
                    config,
                    s,
                    mode == "compare",
                    deadline,
                )
                for s in config.seeds
            ]
            result = render(root, runs, mode == "compare") if is_main() else {}
        if is_main():
            hashes = {
                p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*.jsonl"))
            }
            save_json(
                root / "manifest.json",
                {
                    **job,
                    "data_sha256": hashes,
                    "checkpoints_sha256": {
                        p.relative_to(root).as_posix(): digest(p)
                        for p in sorted(root.rglob("best.pt"))
                    },
                },
            )
        barrier()
        return result
    finally:
        shutdown()
