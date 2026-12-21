import json
import socket
from pathlib import Path

from synthesis.cli import main
from synthesis.io import digest


def cli(*args):
    return main([str(x) for x in args])


def test_offline_demo_and_inference(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("O experimento local tentou abrir conexão")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setenv("SYNTHESIS_API_KEY", "SECRET-FOR-TEST")
    assert cli("doctor") == 0
    assert "SECRET-FOR-TEST" not in capsys.readouterr().out
    run = tmp_path / "demo"
    assert cli("demo", "--config", "configs/ci.yaml", "--output", run) == 0
    for name in ("job.json", "best.pt", "report.md", "results.json", "manifest.json"):
        assert (run / name).stat().st_size > 0
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["environment"]["dependencies"]["torch"]
    for path, sha in manifest["data_sha256"].items():
        assert digest(run / path) == sha
    assert cli("demo", "--config", "configs/ci.yaml", "--output", run) == 1
    assert cli("resume", "--run", run) == 0
    capsys.readouterr()
    assert cli("predict", "--run", run, "--prompt", "Quanto é 12 + 7?") == 0
    assert isinstance(json.loads(capsys.readouterr().out)["answer"], str)
    report = tmp_path / "external.json"
    assert (
        cli(
            "evaluate", "--run", run, "--input", run / "test" / "approved.jsonl", "--output", report
        )
        == 0
    )
    assert json.loads(report.read_text())["n"] == 27
    assert cli("evaluate", "--run", run, "--input", run / "warmup" / "approved.jsonl") == 1


def test_individual_stages(tmp_path):
    first = tmp_path / "generated"
    second = tmp_path / "checked"
    messages = tmp_path / "messages.jsonl"
    assert cli("generate", "--output", first, "--per-group", "2", "--shard-size", "3") == 0
    assert cli("validate", "--input", first / "approved.jsonl", "--output", second) == 0
    assert cli("export", "--input", second / "approved.jsonl", "--output", messages) == 0
    assert len(messages.read_text().splitlines()) == 18
    trained = tmp_path / "trained"
    assert (
        cli(
            "train",
            "--input",
            second / "approved.jsonl",
            "--config",
            "configs/ci.yaml",
            "--output",
            trained,
        )
        == 0
    )
    assert cli("resume", "--run", trained) == 0
    (trained / "train.jsonl").write_text("")
    assert cli("resume", "--run", trained) == 1
    assert (
        cli(
            "validate",
            "--seen",
            first / "approved.jsonl",
            "--input",
            second / "approved.jsonl",
            "--output",
            tmp_path / "audit",
        )
        == 1
    )
    assert cli("generate", "--per-group", "0", "--output", tmp_path / "bad") == 1


def test_human_example_import_and_evaluation(tmp_path):
    data = tmp_path / "human.jsonl"
    out = tmp_path / "checked"
    run = tmp_path / "trained"
    assert cli("demo", "--config", "configs/ci.yaml", "--output", run) == 0
    # Exercise the import contract with a local rule-generated fixture.
    row = json.loads((run / "test" / "approved.jsonl").read_text().splitlines()[0])
    data.write_text(
        json.dumps({k: row[k] for k in ("task", "operands", "answer", "prompt", "split")})
    )
    assert cli("import", "--input", data, "--origin", "test-fixture", "--output", out) == 0
    results = tmp_path / "scores.json"
    assert (
        cli("evaluate", "--input", out / "approved.jsonl", "--run", run, "--output", results) == 0
    )
    assert json.loads(results.read_text())["origins"] == ["test-fixture"]


def test_history_is_not_overwritten(tmp_path):
    existing = tmp_path / "approved.jsonl"
    existing.write_bytes(Path("examples/demo.jsonl").read_bytes())
    original = digest(existing)
    assert (
        cli("validate", "--input", "examples/demo.jsonl", "--seen", existing, "--output", tmp_path)
        == 1
    )
    assert digest(existing) == original
