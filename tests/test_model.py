"""Numerical acceptance tests. Tiny train loss does not measure generalization."""

import random
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from synthesis.data import example, generate
from synthesis.model import Engine, ModelConfig, initialize
from synthesis.transformer import BOS, EOS, IGNORE, PAD, SEP, batch, encode

SMALL = ModelConfig(width=24, heads=2, layers=1, batch_size=4)
SUM = example("sum", ("12", "7"))


def test_causal_mask_blocks_future_bytes():
    model = Engine(SMALL).model.eval()
    x = torch.tensor([[BOS, 5, 6, 7], [BOS, 5, 6, 98]])
    with torch.no_grad():
        logits = model(x)
    torch.testing.assert_close(logits[0, :3], logits[1, :3], atol=1e-6, rtol=0)
    assert not torch.allclose(logits[0, 3], logits[1, 3])


def test_answer_only_and_eos_ignoring_padding():
    a = encode("é?", "09", SMALL)
    b = encode("1", "2", SMALL)
    x, y = batch([a, b], torch.device("cpu"))
    assert x[0].tolist() == [BOS, *"é?".encode(), SEP, *b"09"]
    assert y[0].tolist() == [IGNORE] * 4 + [*b"09", EOS]
    assert x[1].tolist() == [BOS, *b"1", SEP, *b"2", PAD, PAD, PAD]
    assert y[1].tolist() == [IGNORE, IGNORE, *b"2", EOS, IGNORE, IGNORE, IGNORE]
    assert (y != IGNORE).sum().item() == a.tokens + b.tokens == 5
    logits = torch.randn(*x.shape, 260, requires_grad=True)
    F.cross_entropy(logits.transpose(1, 2), y).backward()
    assert torch.count_nonzero(logits.grad[y == IGNORE]) == 0


def test_no_truncated_target_or_unreachable_decoding():
    with pytest.raises(ValueError, match="truncada"):
        encode("123", "12", replace(SMALL, context=6, max_new_tokens=4))
    with pytest.raises(ValueError, match="max_new_tokens"):
        encode("abc", "12", replace(SMALL, max_new_tokens=2))
    with pytest.raises(ValueError, match="vazia"):
        encode("abc", "", SMALL)


def test_decoding_uses_only_prompt_and_stops_independently():
    engine = Engine(replace(SMALL, context=6, max_new_tokens=4))
    with torch.no_grad():
        engine.model.head[-1].weight.zero_()
        engine.model.head[-1].bias.zero_()
        engine.model.head[-1].bias[ord("h")] = 1
    assert engine._generate(["1234", "x"]) == ["h", "hhhh"]
    with torch.no_grad():
        engine.model.head[-1].bias[EOS] = 2
    assert engine.predict("x") == ""


def test_tiny_overfit_and_inference_reload(tmp_path):
    engine = Engine(SMALL)
    start = engine.evaluate([SUM])[SUM.category]
    weights = engine.model.token.weight.detach().clone()
    info = engine.train([SUM], 480)
    assert info["tokens"] == 480
    assert info["steps"] == engine.steps == 40
    assert not torch.equal(weights, engine.model.token.weight)
    end = engine.evaluate([SUM])[SUM.category]
    assert end["loss"] < start["loss"] / 4
    assert engine.predict(SUM.prompt) == SUM.answer
    checkpoint = tmp_path / "tiny.pt"
    engine.save(checkpoint)
    loaded = Engine.from_checkpoint(checkpoint)
    assert loaded.predict(SUM.prompt) == engine.predict(SUM.prompt)
    assert loaded.evaluate([SUM]) == engine.evaluate([SUM])
    assert loaded.parameters_count == sum(p.numel() for p in loaded.model.parameters())


def test_resume_mid_stage_and_before_orchestration_commit(tmp_path, monkeypatch):
    rows, _, _ = generate({"sum:easy": 5, "reverse:hard": 3}, "train", 42)
    config = replace(SMALL, batch_size=2, accumulation=2)
    reference = Engine(config)
    expected = reference.train(rows, 123)
    checkpoint = tmp_path / "state.pt"

    paused = Engine(config)
    monkeypatch.setattr(paused, "_expired", lambda _: paused.steps == 2)
    extra = {"round": 3, "policy": "adaptive"}
    with pytest.raises(TimeoutError):
        paused.train(rows, 123, checkpoint=checkpoint, extra=extra, save_every=1, deadline=1)
    cpu_random, python_random = torch.rand(2), random.random()
    with pytest.raises(ValueError, match="incompatível"):
        Engine(config, seed=43).load(checkpoint)
    resumed = Engine(config)
    assert resumed.load(checkpoint) == extra
    assert torch.equal(torch.rand(2), cpu_random)
    assert random.random() == python_random
    assert resumed.steps == 2
    with pytest.raises(ValueError, match="incompatíveis"):
        resumed.train(rows[::-1], 123)
    with pytest.raises(ValueError, match="incompatíveis"):
        resumed.train(rows, 124)
    persisted = resumed.cursor.elapsed_s
    actual = resumed.train(rows, 123, checkpoint=checkpoint, extra=extra)
    assert actual["train_s"] > persisted > 0.0
    assert actual == {**expected, "train_s": actual["train_s"]}
    assert resumed.steps == reference.steps
    for left, right in zip(resumed.model.parameters(), reference.model.parameters(), strict=True):
        assert torch.equal(left, right)
    committed = Engine(config)
    assert committed.load(checkpoint) == extra
    assert committed.train(rows, 123) == actual
    assert committed.steps == reference.steps
    assert committed.train(rows, 1)["tokens"] == 1
    assert committed.steps == reference.steps + 1


def test_accumulation_matches_one_global_batch():
    rows, _, _ = generate({"sum:easy": 2, "reverse:hard": 2}, "train", 1)
    budget = sum(len(row.answer.encode()) + 1 for row in rows)
    full = Engine(SMALL)
    micro = Engine(replace(SMALL, batch_size=1, accumulation=4))
    expected = full.train(rows, budget)
    actual = micro.train(rows, budget)
    assert expected["steps"] == actual["steps"] == 1
    assert actual["loss"] == pytest.approx(expected["loss"])
    torch.testing.assert_close(full.model.token.weight, micro.model.token.weight)


def test_evaluation_aggregates_by_task_and_rejects_training_on_holdouts():
    rows, _, _ = generate({"sum:easy": 3, "reverse:hard": 2}, "validation", 42)
    engine = Engine(SMALL)
    report = engine.evaluate(rows)
    assert report["sum:easy"]["n"] == 3
    assert report["reverse:hard"]["tokens"] == 18
    with pytest.raises(ValueError, match="treino"):
        engine.train(rows, 20)
    with pytest.raises(ValueError, match="aprovados"):
        engine.train([replace(SUM, status="pending")], 10)


@pytest.mark.parametrize(
    "invalid",
    [
        {"heads": 5},
        {"context": True},
        {"max_new_tokens": 129},
        {"layers": -1},
        {"learning_rate": float("nan")},
        {"precision": "int4"},
        {"batch_size": 1024},
    ],
)
def test_invalid_config(invalid):
    with pytest.raises(ValueError):
        ModelConfig(**invalid)


def test_actionable_profile_errors(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        initialize("single_gpu")
    with pytest.raises(ValueError, match="torchrun"):
        initialize("cluster")
    with pytest.raises(ValueError, match="fp32"):
        Engine(replace(SMALL, precision="bf16"))


def test_atomic_checkpoint_preserves_last_good_file(tmp_path, monkeypatch):
    engine = Engine(SMALL)
    path = tmp_path / "state.pt"
    engine.save(path, {"round": 0})

    def interrupted_save(contents, file):
        file.write(b"invalid")
        raise OSError("full disk")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk"):
        engine.save(path, {"round": 1})
    assert engine.load(path) == {"round": 0}
    assert list(tmp_path.iterdir()) == [path]
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="ilegível"):
        engine.load(path)


def test_auto_precision_uses_native_bf16_when_available(monkeypatch):
    from synthesis.distributed import precision_for

    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    assert precision_for(cuda, "auto") == "fp16"
    with pytest.raises(ValueError, match="BF16"):
        precision_for(cuda, "bf16")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: True)
    assert precision_for(cuda, "auto") == "bf16"
    assert precision_for(cuda, "fp32") == "fp32"
