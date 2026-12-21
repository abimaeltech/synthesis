import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from synthesis import experiment
from synthesis.checkpoint import read_checkpoint
from synthesis.config import Config, load_config
from synthesis.data import CATEGORIES, read_records
from synthesis.experiment import execute
from synthesis.io import digest
from synthesis.model import Engine
from synthesis.report import paired, summarize
from synthesis.sampling import adaptive, allocate, replay_indices, uniform

SMALL = load_config(Path("configs/ci.yaml"))


def test_smoothing_coverage_ties_and_replay():
    scores = {"hard": {"correct": 0, "n": 8}, "easy": {"correct": 8, "n": 8}}
    assert adaptive(scores) == pytest.approx({"hard": 0.82, "easy": 0.18})
    assert adaptive(scores, 1) == uniform(scores)
    assert allocate(adaptive(scores), 100, 42) == {"hard": 82, "easy": 18}
    assert allocate(adaptive(scores), 2, 42) == {"hard": 1, "easy": 1}
    assert allocate(uniform(scores), 51, 42) == allocate(uniform(scores), 51, 42)
    assert sum(allocate(uniform(scores), 51, 42).values()) == 51
    assert len(set(replay_indices(range(100), 75, 0.25, 7))) == 25
    assert len(replay_indices(range(3), 100, 0.9, 7)) == 3
    with pytest.raises(ValueError):
        allocate(uniform(scores), 1, 42)


def test_macro_is_not_micro_and_loss_is_token_weighted():
    metrics = summarize(
        {
            "a": {"n": 1, "correct": 1, "loss": 1, "tokens": 2},
            "b": {"n": 3, "correct": 0, "loss": 3, "tokens": 6},
        }
    )
    assert metrics["macro"] == 0.5
    assert metrics["loss"] == 2.5

    def run(delta):
        return {
            "initial": {"test": metrics},
            "policies": {
                "uniform": {"test": metrics},
                "adaptive": {"test": dict(metrics, macro=metrics["macro"] + delta)},
            },
        }

    d = paired([run(0.1), run(-0.1), run(0)], "test")["delta_pp"]
    assert d["mean"] == pytest.approx(0)
    assert d["sd"] == pytest.approx(10)


@pytest.mark.parametrize(
    "text",
    [
        "model: [4]",
        "rounds: true",
        "seeds: [42,42]",
        "seeds: [false]",
        "replay: 1",
        "warm_tokens: 0",
        "policy: unknown",
        "new_per_round: 1",
        "uniform_mix: .nan",
        "rounds: 3\nrounds: 4",
        "profile: xyz",
        "unrecognized: 5",
        "model: {width: 33, heads: 4}",
        "a: !!python/object/apply:os.getcwd []",
    ],
)
def test_invalid_yaml(tmp_path, text):
    source = tmp_path / "bad.yaml"
    source.write_text(text)
    with pytest.raises(ValueError):
        load_config(source)


def test_shipped_configs_round_trip():
    for name in ("comparison", "ci", "rtx3090", "cluster"):
        cfg = load_config(Path("configs") / f"{name}.yaml")
        assert Config.parse(cfg.to_dict()) == cfg
    assert len(load_config(Path("configs/comparison.yaml")).seeds) >= 3


def test_shared_warmup_and_test_isolation(tmp_path, monkeypatch):
    cfg = replace(SMALL, rounds=2, round_tokens=173, new_per_round=72)
    first = execute(tmp_path / "first", "compare", cfg)
    root = tmp_path / "first" / "seed-42"
    run = first["runs"][0]
    test_ids = {r.group_id for r in read_records(root / "test" / "approved.jsonl")}
    assert len(test_ids) == cfg.test_per_group * len(CATEGORIES)
    novel = read_records(root / "test" / "novel.jsonl")
    assert {r.group_id for r in novel} == test_ids
    validation = {r.group_id for r in read_records(root / "validation" / "approved.jsonl")}
    assert test_ids.isdisjoint(validation)
    for name, arm in run["policies"].items():
        assert arm["tokens"] == cfg.warm_tokens + 2 * cfg.round_tokens
        assert arm["deviation"] == 0
        parent = root / "warmup" / "end.pt"
        seen = read_records(root / "warmup" / "approved.jsonl")
        for i, stage in enumerate(arm["stages"][1:], 1):
            directory = root / name / f"round-{i:03d}"
            ckpt = read_checkpoint(directory / "end.pt")
            assert ckpt["extra"]["stage"]["parent"] == digest(parent)
            parent = directory / "end.pt"
            assert set(stage["replay_ids"]) <= {r.id for r in seen}
            seen.extend(read_records(directory / "approved.jsonl"))
            assert stage["generation"]["approved"] == stage["generation"]["requested"]
        groups = {r.group_id for r in seen}
        assert len(groups) == len(seen)
        assert groups.isdisjoint(validation | test_ids)

    evaluate = Engine.evaluate

    def change_test_only(engine, rows):
        scores = evaluate(engine, rows)
        if rows[0].split == "test":
            for key in ("uniform", "adaptive"):
                assert (tmp_path / "second" / "seed-42" / key / "best.pt").exists()
            for group in scores.values():
                group["correct"] = group["n"]
        return scores

    monkeypatch.setattr(Engine, "evaluate", change_test_only)
    second = execute(tmp_path / "second", "compare", cfg)
    for name, other in second["runs"][0]["policies"].items():
        assert other["test"]["macro"] == 1
        assert other["selected_round"] == run["policies"][name]["selected_round"]
        for i in (1, 2):
            relative = Path("seed-42") / name / f"round-{i:03d}"
            for filename in ("sampling.json", "approved.jsonl"):
                assert digest(tmp_path / "first" / relative / filename) == digest(
                    tmp_path / "second" / relative / filename
                )


def test_interrupted_job_resumes_exactly(tmp_path, monkeypatch):
    cfg = replace(SMALL, save_every=1)
    target = tmp_path / "interrupted"
    save = Engine.save

    def stop_after_checkpoint(engine, path, extra=None):
        save(engine, path, extra)
        if path.name == "progress.pt" and path.parent.name == "round-001":
            raise TimeoutError("interrupted")

    with monkeypatch.context() as scoped:
        scoped.setattr(Engine, "save", stop_after_checkpoint)
        with pytest.raises(TimeoutError):
            execute(target, "demo", cfg)
    assert (target / "adaptive" / "round-001" / "progress.pt").exists()
    with pytest.raises(ValueError, match="configuração"):
        execute(target, "resume", replace(cfg, rounds=3))
    resumed = execute(target, "resume")
    clean = execute(tmp_path / "clean", "demo", cfg)
    assert (
        resumed["runs"][0]["policies"]["adaptive"]["test"]
        == clean["runs"][0]["policies"]["adaptive"]["test"]
    )

    def end(path):
        return read_checkpoint(path / "adaptive" / "round-001" / "end.pt")

    a, b = end(target), end(tmp_path / "clean")
    assert a["steps"] == b["steps"]
    assert all(torch.equal(t, b["model"][key]) for key, t in a["model"].items())
    assert not (target / "adaptive" / "round-001" / "progress.pt").exists()
    (target / "warmup" / "approved.jsonl").write_text("")
    with pytest.raises(ValueError, match="incompatíveis"):
        execute(target, "resume")


def test_stagnation_is_paired_and_reports_deviation(tmp_path, monkeypatch):
    original = Engine.evaluate

    def constant(engine, rows):
        groups = original(engine, rows)
        for g in groups.values():
            g.update(correct=0, loss=1.0)
        return groups

    monkeypatch.setattr(Engine, "evaluate", constant)
    runs = execute(tmp_path / "early", "compare", replace(SMALL, patience=1, rounds=3))["runs"]
    assert runs[0]["stop"] == "estagnação conjunta"
    for arm in runs[0]["policies"].values():
        assert arm["selected_round"] == 0
        assert arm["deviation"] == -2 * SMALL.round_tokens


def test_generation_deficit_has_diagnostic(tmp_path):
    with pytest.raises(ValueError, match="Déficit"):
        experiment.execute(tmp_path, "demo", replace(SMALL, max_attempts=1))
    diagnostics = [json.loads(p.read_text()) for p in tmp_path.glob("*/stats.json")]
    assert any(s["deficit"] for s in diagnostics)
    for stats in diagnostics:
        assert stats["accepted"] + sum(stats["deficit"].values()) == sum(
            stats["requested"].values()
        )
        assert stats["draws"] == sum(stats["requested"].values())
    assert not (tmp_path / "best.pt").exists()


def test_interruption_during_metrics_commit(tmp_path, monkeypatch):
    target = tmp_path / "demo"
    save = Engine.save

    def interrupt(engine, path, extra=None):
        save(engine, path, extra)
        if path.name == "end.pt":
            raise RuntimeError("simulated crash")

    with monkeypatch.context() as scoped:
        scoped.setattr(Engine, "save", interrupt)
        with pytest.raises(RuntimeError, match="simulated crash"):
            execute(target, "demo", SMALL)
    warm = target / "warmup"
    assert (warm / "progress.pt").exists()
    assert not (warm / "metrics.json").exists()
    execute(target, "resume")
    assert not (warm / "progress.pt").exists()
    assert json.loads((warm / "metrics.json").read_text())["tokens"] == SMALL.warm_tokens
