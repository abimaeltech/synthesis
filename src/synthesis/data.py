"""Public data API. Both generation modes pass through the same filters."""

import json
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from random import Random

from .io import save_json
from .quality import Filters, validate
from .records import (
    SPLITS,
    VERSION,
    Record,
    derived,
    digest,
    example,
    group_id,
    metric,
    novel_variant,
    partition,
    variants,
)
from .storage import export_messages, read_records, save_dataset, validate_file, write_records
from .tasks import CATEGORIES, TASKS

MAX_REJECTIONS = 100_000

__all__ = [
    "CATEGORIES",
    "Record",
    "derived",
    "example",
    "export_messages",
    "generate",
    "generate_shards",
    "metric",
    "novel_variant",
    "read_records",
    "validate",
    "validate_file",
    "variants",
    "write_records",
]


def _slots(
    counts: dict[str, int], split: str, seed: int, novel: bool, max_attempts: int
) -> Iterator[tuple[str, int]]:
    if split not in SPLITS or (novel and split != "test"):
        raise ValueError("Use train, validation ou test. Formato inédito somente para test")
    if type(seed) is not int or type(max_attempts) is not int or not 1 <= max_attempts <= 10000:
        raise ValueError("Informe semente inteira e limite de 1 a 10000 tentativas")
    if any(k not in CATEGORIES or type(v) is not int or v < 0 for k, v in counts.items()):
        raise ValueError("Categoria desconhecida ou contagem inválida")
    if sum(counts.values()) > 100_000:
        raise ValueError("Gere no máximo 100000 exemplos por execução")
    for category in CATEGORIES:
        for i in range(counts.get(category, 0)):
            yield category, i


def _fill(
    slots: Iterable[tuple[str, int]],
    filters: Filters,
    split: str,
    seed: int,
    novel: bool,
    max_attempts: int,
) -> Iterator[Record]:
    for category, slot in slots:
        task, level = category.split(":")
        # Independent streams keep common slots paired even when allocations differ.
        rng = Random(digest([seed, split, category, slot]))
        for _ in range(max_attempts):
            if len(filters.rejected) >= MAX_REJECTIONS:
                return  # Bound the in-memory audit log even if the population is exhausted.
            filters.draws += 1
            args = TASKS[task].draw(rng, level)
            if partition(group_id(task, args)) != split:
                continue  # No prompt or answer is created outside this partition.
            candidate = example(task, args, seed=seed, novel=novel, rng=rng)
            record = filters.apply(candidate.to_dict())
            if record is not None:
                yield record
                break


def generate(
    counts: dict[str, int],
    split: str,
    seed: int,
    *,
    seen: Sequence[Record] = (),
    novel: bool = False,
    max_attempts: int = 100,
    threshold: float = 0.95,
) -> tuple[list[Record], list[dict], dict]:
    filters = Filters(seen, threshold, unique=True)
    slots = _slots(counts, split, seed, novel, max_attempts)
    records = list(_fill(slots, filters, split, seed, novel, max_attempts))
    return records, filters.rejected, filters.stats(counts)


def generate_shards(
    output: Path,
    counts: dict[str, int],
    split: str,
    seed: int,
    *,
    shard_size: int = 128,
    novel: bool = False,
    max_attempts: int = 100,
    threshold: float = 0.95,
) -> dict:
    """Persist a hash chain of complete chunks and replay the index on resume."""
    output = Path(output)
    if type(shard_size) is not int or not 1 <= shard_size <= 10000:
        raise ValueError("Use fragmentos de 1 a 10000 exemplos")
    slots = _slots(counts, split, seed, novel, max_attempts)
    filters = Filters((), threshold, unique=True)
    key = digest([VERSION, counts, split, seed, shard_size, novel, max_attempts, threshold])
    records: list[Record] = []
    part = 0
    while batch := list(islice(slots, shard_size)):
        path = output / "shards" / f"{part:06d}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            if (
                not isinstance(saved, dict)
                or saved.pop("digest", None) != digest(saved)
                or saved.get("previous") != key
            ):
                raise ValueError(
                    f"Fragmento alterado ou configuração incompatível em {path}. Use nova pasta"
                )
            for row in saved["approved"]:
                record = filters.apply(row)
                if record is None:
                    raise ValueError(f"Dados incompatíveis em {path}")
                records.append(record)
            for row in saved["rejected"]:
                filters.reject(row, row["reasons"][0])
            filters.draws = saved["draws"]
        else:
            offset = len(filters.rejected)
            fresh = list(_fill(batch, filters, split, seed, novel, max_attempts))
            saved = {
                "previous": key,
                "approved": [r.to_dict() for r in fresh],
                "rejected": filters.rejected[offset:],
                "draws": filters.draws,
            }
            save_json(path, {**saved, "digest": digest(saved)})
            records.extend(fresh)
        key = digest(saved)
        part += 1
        if len(filters.rejected) >= MAX_REJECTIONS:
            break
    stats = filters.stats(counts)
    save_dataset(output, records, filters.rejected, stats)
    if stats["deficit"]:
        raise ValueError(
            f"Déficit {stats['deficit']}. Confira {output / 'stats.json'} e aumente o limite de tentativas ou reduza a amostra"
        )
    return stats
