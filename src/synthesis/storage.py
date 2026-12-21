"""UTF-8 JSONL boundaries. Never treat fields from a file as executable code."""

import json
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .io import save_json
from .quality import Filters
from .records import Record, example
from .tasks import TASKS

MAX_LINE = 32768


def _write(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        temp = Path(f.name)
        try:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_records(path: str | Path, records: Iterable[Record]) -> None:
    _write(Path(path), (r.to_dict() for r in records))


def _object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Chaves repetidas")
    return obj


def _rows(path: Path) -> Iterator[dict]:
    with path.open("rb") as f:
        n = 0
        while raw := f.readline(MAX_LINE + 1):
            n += 1
            if n > 100000:
                raise ValueError("Use fragmentos de até 100000 linhas")
            if len(raw) > MAX_LINE:
                while raw and not raw.endswith(b"\n"):
                    raw = f.readline(MAX_LINE + 1)
                yield {"line": n, "error": "oversized"}
                continue
            try:
                data = json.loads(raw.decode("utf8"), object_pairs_hook=_object)
                if not isinstance(data, dict):
                    raise ValueError
                # Refuse non-finite numbers and isolated Unicode surrogates.
                json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
            except (ValueError, RecursionError):
                yield {"line": n, "error": "invalid_json"}
            else:
                yield data


def read_records(path: str | Path) -> list[Record]:
    """Fail closed for consumers of an approved dataset."""
    records = []
    filters = Filters((), 1.0)
    for n, row in enumerate(_rows(Path(path)), start=1):
        record = filters.apply(row)
        if record is None or row.get("status") != "approved":
            raise ValueError(f"Registro inválido, repetido ou não aprovado na linha {n} de {path}")
        records.append(record)
    return records


def _import_row(row: dict, origin: str, license: str) -> dict:
    if row.keys() - {"task", "operands", "prompt", "answer", "split"}:
        raise ValueError
    if any(
        not isinstance(row.get(k), str) or not row[k].strip() for k in ("task", "prompt", "answer")
    ):
        raise ValueError
    if row["task"] not in TASKS:
        return {**row, "origin": origin, "license": license, "status": "review"}
    if not isinstance(row.get("operands"), list) or not all(
        isinstance(v, str) for v in row["operands"]
    ):
        raise ValueError
    base = example(row["task"], tuple(row["operands"]))
    candidate = replace(
        base,
        origin=origin,
        license=license,
        prompt=row["prompt"],
        answer=row["answer"],
        split=row.get("split", base.split),
        seed=0,
        generator_version="import-v1",
        sampling={},
        status="pending",
    )
    return replace(candidate, id=candidate.stable_id()).to_dict()


def save_dataset(
    output: Path, records: Iterable[Record], rejected: list[dict], stats: dict
) -> None:
    write_records(output / "approved.jsonl", records)
    _write(output / "rejected.jsonl", (r for r in rejected if r["status"] != "review"))
    _write(output / "review.jsonl", (r for r in rejected if r["status"] == "review"))
    save_json(output / "stats.json", stats)


def validate_file(
    source: Path,
    output: Path,
    *,
    origin: str | None = None,
    license: str = "private",
    seen: Sequence[Record] = (),
    threshold: float = 0.95,
) -> dict:
    if Path(source).resolve() in {
        (Path(output) / name).resolve()
        for name in ("approved.jsonl", "rejected.jsonl", "review.jsonl", "stats.json")
    }:
        raise ValueError("Escolha outro diretório de saída para preservar a entrada")
    if origin is not None:
        if not all(
            isinstance(v, str) and v.strip() and len(v.encode()) <= 256 for v in (origin, license)
        ):
            raise ValueError("Declare a origem e as condições de uso em até 256 bytes cada")
        if origin in ("rules", "teacher"):
            raise ValueError("Use uma origem própria. rules e teacher são reservadas")
    filters = Filters(seen, threshold)
    records = []
    for row in _rows(Path(source)):
        if origin is not None:
            try:
                row = _import_row(row, origin, license)
            except (TypeError, ValueError):
                filters.reject(row, "schema")
                continue
            if row.get("status") == "review":
                filters.reject(row, "review")
                continue
        if record := filters.apply(row):
            records.append(record)
    stats = filters.stats()
    save_dataset(Path(output), records, filters.rejected, stats)
    return stats


def export_messages(source: Path, output: Path) -> int:
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("Escolha outro arquivo de saída para preservar a entrada")
    records = read_records(source)
    if not records or any(r.split != "train" for r in records):
        raise ValueError("Para SFT, forneça apenas exemplos aprovados de treino")
    _write(
        Path(output),
        (
            {
                "messages": [
                    {"role": "user", "content": r.prompt},
                    {"role": "assistant", "content": r.answer},
                ]
            }
            for r in records
        ),
    )
    return len(records)
