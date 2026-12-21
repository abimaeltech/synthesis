"""Optional end-to-end SFT test creates all weights and vocabulary locally."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from synthesis import lora
from synthesis.data import generate, write_records


class TinyCodec:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


def test_sft_response_only_and_no_truncation():
    rows = generate({"sum:easy": 1, "reverse:hard": 1}, "train", 42)[0]
    examples = [lora._encode(r, TinyCodec(), 128) for r in rows]
    batch = lora._batch(examples, 2, "cpu")
    for i, r in enumerate(rows):
        n = len(r.prompt) + 2
        expected = [ord(c) for c in r.answer] + [2]
        y = batch["labels"][i].tolist()
        assert y[:n] == [-100] * n
        assert y[n : n + len(expected)] == expected
        assert all(v == -100 for v in y[n + len(expected) :])
        assert batch["attention_mask"][i].sum().item() == n + len(expected)
    with pytest.raises(ValueError, match="max_length"):
        lora._encode(rows[0], TinyCodec(), 4)


def test_sft_config_and_data(tmp_path):
    raw = yaml.safe_load(Path("configs/lora.yaml").read_text())
    cfg = lora.SFTConfig(**raw)
    assert cfg.device == "cuda" and cfg.batch_size == 1
    raw.update(device="cpu", precision="fp16")
    with pytest.raises(ValueError, match="fp32"):
        lora._dtype(lora.SFTConfig(**raw))
    raw["precision"] = "auto"
    config, source = tmp_path / "config", tmp_path / "test"
    config.write_text(yaml.safe_dump(raw))
    write_records(source, generate({"sum:easy": 1}, "validation", 42)[0])
    with pytest.raises(ValueError, match="treino"):
        lora.run_lora(config, source, tmp_path / "out")
    with pytest.raises(ValueError, match="max_steps"):
        lora.SFTConfig(**{**raw, "max_steps": True})


def test_train_and_resume_tiny_llama(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("peft")
    from safetensors.torch import load_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    base = tmp_path / "base"
    raw = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, **{str(i): i + 3 for i in range(10)}},
            unk_token="[UNK]",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Digits(individual_digits=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]"
    )
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_dropout=0.1,
            vocab_size=13,
            max_position_embeddings=128,
        )
    )
    model.save_pretrained(base)
    cfg = tmp_path / "config.yaml"
    source = tmp_path / "train.jsonl"
    raw = {
        "device": "cpu",
        "model_dir": str(base),
        "target_modules": ["q_proj", "v_proj"],
        "rank": 2,
        "alpha": 4,
        "gradient_accumulation": 2,
        "checkpoint_every": 1,
        "batch_size": 2,
        "epochs": 2,
    }
    cfg.write_text(yaml.safe_dump(raw))
    records = generate({"sum:easy": 5}, "train", 42)[0]
    write_records(source, records)
    run = tmp_path / "run"
    full = lora.run_lora(cfg, source, run)
    assert full["steps"] == 4
    assert full["supervised_tokens"] == 2 * sum(len(r.answer) + 1 for r in records)
    assert json.loads((run / "manifest.json").read_text())["trainable"] > 0
    assert (run / "adapter" / "tokenizer.json").is_file()
    expected = load_file(run / "adapter" / "adapter_model.safetensors")
    assert any(t.abs().sum() > 0 for k, t in expected.items() if "lora_B" in k)

    partial = tmp_path / "partial"
    original = lora._checkpoint

    def interrupt(path, state):
        original(path, state)
        raise RuntimeError("interrompido")

    with monkeypatch.context() as m:
        m.setattr(lora, "_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="interrompido"):
            lora.run_lora(cfg, source, partial)
    resumed = lora.run_lora(cfg, source, partial, resume=True)
    assert full == resumed
    actual = load_file(partial / "adapter" / "adapter_model.safetensors")
    assert all(torch.equal(actual[k], v) for k, v in expected.items())
    write_records(source, records[:-1])
    with pytest.raises(ValueError, match="incompatível"):
        lora.run_lora(cfg, source, partial, resume=True)
