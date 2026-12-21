"""Versioned records, group assignment and task-aware constructors."""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, fields, replace
from random import Random
from typing import Self

from .tasks import TASKS, Operands

SPLITS = ("train", "validation", "test")
VERSION = "rules-v1"


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def group_id(task: str, operands: Operands) -> str:
    return digest([task, TASKS[task].canonical(operands)])


def partition(group: str) -> str:
    bucket = int(group, 16) % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _text(value: object, limit: int = 256) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value.encode()) <= limit


@dataclass(frozen=True, slots=True)
class Record:
    id: str
    group_id: str
    task: str
    difficulty: str
    operands: Operands
    prompt: str
    answer: str
    split: str
    seed: int
    sampling: dict
    schema_version: str = "1.0"
    language: str = "pt-BR"
    origin: str = "rules"
    generator_version: str = VERSION
    lineage: tuple[str, ...] = ()
    model: str | None = None
    revision: str | None = None
    license: str = "Apache-2.0"
    status: str = "approved"
    reasons: tuple[str, ...] = ()

    @property
    def category(self) -> str:
        return f"{self.task}:{self.difficulty}"

    def to_dict(self) -> dict:
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        for key in ("operands", "lineage", "reasons"):
            values[key] = list(values[key])
        return values

    @classmethod
    def from_dict(cls, row: dict) -> Self:
        if not isinstance(row, dict) or row.keys() != {f.name for f in fields(cls)}:
            raise ValueError("Campos ausentes ou desconhecidos")
        row = dict(row)
        for key in ("operands", "lineage", "reasons"):
            v = row[key]
            if not isinstance(v, list) or len(v) > 32 or not all(map(_text, v)):
                raise ValueError(f"Lista inválida em {key}")
            row[key] = tuple(v)
        for key in (
            "id",
            "group_id",
            "task",
            "difficulty",
            "prompt",
            "answer",
            "origin",
            "license",
            "generator_version",
            "split",
            "status",
        ):
            if not _text(row[key]):
                raise ValueError(f"Texto inválido em {key}")
        if row["origin"] == "teacher":
            if not row["lineage"] or not _text(row["model"]) or not _text(row["revision"]):
                raise ValueError("Informe semente ancestral, modelo e revisão do professor")
        elif (
            row["model"] is not None
            or row["revision"] is not None
            or row["generator_version"] == "teacher-v1"
        ):
            raise ValueError("Metadados do professor exigem origem teacher")
        if row["origin"] == "rules" and row["generator_version"] != VERSION:
            raise ValueError("Versão incompatível com as regras")
        if (
            row["schema_version"] != "1.0"
            or row["language"] != "pt-BR"
            or row["split"] not in SPLITS
            or row["status"] not in ("approved", "pending", "rejected", "review")
            or type(row["seed"]) is not int
            or not isinstance(row["sampling"], dict)
            or len(json.dumps(row["sampling"], allow_nan=False)) > 4096
            or not row["operands"]
        ):
            raise ValueError("Metadados inválidos")
        return cls(**row)

    def stable_id(self) -> str:
        # Including the group prefix lets a standalone child check split consistency
        # with each declared ancestor even without distributing its source prompts.
        return self.group_id + "." + digest([normalize(self.prompt), self.answer, self.lineage])

    def valid_ancestors(self) -> bool:
        return len(set(self.lineage)) == len(self.lineage) and all(
            parent.startswith(self.group_id + ".") and re.fullmatch(r"[0-9a-f]{64}", parent[65:])
            for parent in self.lineage
        )


def example(
    task: str, operands: Operands, seed: int = 42, *, novel: bool = False, rng: Random | None = None
) -> Record:
    spec = TASKS[task]
    difficulty = spec.level(operands)
    group = group_id(task, operands)
    split = partition(group)
    if novel and split != "test":
        raise ValueError("Formato reservado exclusivamente ao teste")
    index = -1 if novel else (rng or Random(seed)).randrange(len(spec.templates))
    template = spec.held_out if novel else spec.templates[index]
    r = Record(
        "",
        group,
        task,
        difficulty,
        operands,
        template.format(*operands),
        spec.solve(operands),
        split,
        seed,
        {"template": index},
    )
    return replace(r, id=r.stable_id())


def variants(r: Record) -> list[str]:
    return [template.format(*r.operands) for template in TASKS[r.task].templates]


def novel_variant(r: Record) -> Record:
    if r.split != "test":
        raise ValueError("Use apenas exemplos de teste")
    novel = example(r.task, r.operands, seed=r.seed, novel=True)
    child = replace(novel, lineage=(*r.lineage, r.id), license=r.license)
    return replace(child, id=child.stable_id())


def derived(
    parent: Record,
    prompt: str,
    answer: str,
    *,
    model: str,
    revision: str,
    sampling: dict,
    seed: int,
    license: str,
    generator_version: str = "teacher-v1",
) -> Record:
    child = replace(
        parent,
        prompt=prompt,
        answer=answer,
        origin="teacher",
        model=model,
        revision=revision,
        sampling=sampling,
        seed=seed,
        license=license,
        generator_version=generator_version,
        lineage=(*parent.lineage, parent.id),
        status="pending",
        reasons=(),
    )
    return replace(child, id=child.stable_id())


def metric(record: Record, prediction: str) -> bool:
    return TASKS[record.task].metric(record.answer, prediction)
