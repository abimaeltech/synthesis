"""The only HTTP service in these tests listens on a random local port."""

import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from synthesis.data import generate, read_records, write_records
from synthesis.teacher import run_teacher


@pytest.fixture
def chat(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with server.lock:
                server.requests.append(body)
                server.active += 1
                server.peak = max(server.peak, server.active)
                status = server.statuses.pop(0) if server.statuses else 200
            try:
                time.sleep(server.delay)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if status != 200:
                    return
                fields = json.loads(body["messages"][1]["content"])
                assert not set(fields) & {"id", "answer", "origin", "lineage", "license"}
                assert body["stream"] is False and body["model"] == "professor-local"
                result = {}
                if "allowed" in fields:
                    result["prompt"] = fields["allowed"][0]
                if "allowed" not in fields or "prompt" not in fields:
                    result["answer"] = str(sum(map(int, fields["operands"])))
                reply = {
                    "choices": [{"message": {"content": server.override or json.dumps(result)}}],
                    "usage": {"prompt_tokens": 37, "completion_tokens": 5},
                }
                self.wfile.write(json.dumps(reply).encode())
            finally:
                with server.lock:
                    server.active -= 1

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.lock = threading.Lock()
        server.requests, server.statuses = [], []
        server.active, server.peak, server.delay = 0, 0, 0
        server.override = None
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def setup_paths(tmp_path, chat=None, split="train", n=1, **kwargs):
    cfg = yaml.safe_load(Path("configs/teacher.yaml").read_text(encoding="utf-8"))
    if chat:
        cfg["endpoint"] = f"http://127.0.0.1:{chat.server_port}/v1/chat/completions"
    cfg.update(kwargs)
    config, source, out = tmp_path / "teacher.yaml", tmp_path / "seeds.jsonl", tmp_path / "output"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_records(source, generate({"sum:easy": n}, split, 42)[0])
    return config, source, out


def test_retry_cache_and_configuration(tmp_path, chat):
    chat.statuses = [503, 200]
    args = setup_paths(tmp_path, chat)
    stats = run_teacher(*args)
    assert stats["attempts"] == 2 and len(chat.requests) == 2
    assert stats["prompt_tokens"] == 37 and stats["completion_tokens"] == 5
    (seed,) = read_records(args[1])
    target = args[2] / "approved.jsonl"
    (child,) = read_records(target)
    assert child.group_id == seed.group_id and child.lineage == (seed.id,)
    assert child.origin == "teacher" and child.prompt != seed.prompt and child.answer == seed.answer
    stats = run_teacher(*args)
    assert stats["cache_hits"] == 1 and stats["attempts"] == stats["prompt_tokens"] == 0
    assert read_records(target) == [child] and len(chat.requests) == 2
    run_teacher(*setup_paths(tmp_path, chat, revision="local-v2"))
    assert len(chat.requests) == 3


@pytest.mark.parametrize("payload", [b"{", b"[]", b"{}"])
def test_malformed_cache_is_requeried(tmp_path, chat, payload):
    args = setup_paths(tmp_path, chat)
    assert run_teacher(*args)["approved"] == 1 and len(chat.requests) == 1
    (cache_file,) = (args[2] / "cache").glob("*.json")
    cache_file.write_bytes(payload)
    stats = run_teacher(*args)
    assert stats["approved"] == 1 and stats["cache_hits"] == 0 and stats["attempts"] == 1
    assert len(chat.requests) == 2
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert isinstance(cached, dict) and isinstance(cached["content"], str) and cached["content"]
    assert cached["usage"] == {"prompt_tokens": 37, "completion_tokens": 5}
    resumed = run_teacher(*args)
    assert resumed["cache_hits"] == 1 and resumed["attempts"] == 0 and len(chat.requests) == 2


@pytest.mark.parametrize("mode", ["instruct", "distill"])
def test_modes_and_concurrency(tmp_path, chat, mode):
    chat.delay = 0.03
    cfg, source, out = setup_paths(tmp_path, chat, n=5, concurrency=2)
    stats = run_teacher(cfg, source, out, mode=mode)
    assert stats["approved"] == 5 and 1 <= chat.peak <= 2
    for s, r in zip(read_records(source), read_records(out / "approved.jsonl"), strict=True):
        assert s.answer == r.answer and r.lineage == (s.id,)
        assert (s.prompt == r.prompt) == (mode == "distill")
        assert r.sampling["mode"] == mode


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ('{"answer":"-9999"}', "answer"),
        ('{"answer":42}', "invalid_content"),
        ('{"answer":"77","answer":"74"}', "invalid_content"),
        ("print('texto sem JSON')", "invalid_content"),
    ],
)
def test_untrusted_outputs(tmp_path, chat, content, reason):
    chat.override = content
    args = setup_paths(tmp_path, chat)
    with pytest.raises(RuntimeError, match="Déficit"):
        run_teacher(*args, mode="distill")
    assert read_records(args[2] / "approved.jsonl") == []
    rejected = json.loads((args[2] / "rejected.jsonl").read_text())
    assert rejected["reasons"] == [reason]
    stats = json.loads((args[2] / "stats.json").read_text())
    assert stats["deficit"] == 1 and stats["completion_tokens"] == 5


def test_no_redirect_and_finite_retries(tmp_path, chat):
    args = setup_paths(tmp_path, chat, attempts=2)
    chat.statuses = [302, 503, 503, 200]
    with pytest.raises(RuntimeError):
        run_teacher(*args)
    assert len(chat.requests) == 1
    with pytest.raises(RuntimeError):
        run_teacher(*args)
    assert len(chat.requests) == 3


def test_recheck_cache_against_later_history(tmp_path, chat):
    args = setup_paths(tmp_path, chat)
    run_teacher(*args)
    history = tmp_path / "prior.jsonl"
    write_records(history, read_records(args[2] / "approved.jsonl"))
    with pytest.raises(RuntimeError, match="Déficit"):
        run_teacher(*args, seen=history)
    assert len(chat.requests) == 1
    assert read_records(args[2] / "approved.jsonl") == []
    assert json.loads((args[2] / "rejected.jsonl").read_text())["reasons"] == ["duplicate"]
    with pytest.raises(ValueError, match="preservar"):
        run_teacher(*args, seen=args[2] / "approved.jsonl")


def test_cli(tmp_path, chat):
    from synthesis.cli import main

    cfg, source, out = setup_paths(tmp_path, chat)
    argv = ["teacher", "--config", str(cfg), "--input", str(source), "--output", str(out)]
    assert main(argv) == 0
    assert len(read_records(out / "approved.jsonl")) == 1
    chat.override = '{"answer":"-1"}'
    assert main([*argv, "--mode", "distill"]) != 0


def test_protect_partitions_and_privacy(tmp_path):
    with pytest.raises(ValueError, match="treino"):
        run_teacher(*setup_paths(tmp_path, split="test"))
    args = setup_paths(tmp_path, endpoint="https://teacher.example.invalid/v1/chat/completions")
    with pytest.raises(ValueError, match="allow-external"):
        run_teacher(*args)
    private = replace(read_records(args[1])[0], origin="private")
    write_records(args[1], [private])
    with pytest.raises(ValueError, match="públicas"):
        run_teacher(*args, allow_external=True)
    with pytest.raises(ValueError, match="credenciais"):
        run_teacher(*setup_paths(tmp_path, endpoint="http://a@localhost/v1/chat/completions"))
    with pytest.raises(ValueError, match="attempts"):
        run_teacher(*setup_paths(tmp_path, attempts=True))
