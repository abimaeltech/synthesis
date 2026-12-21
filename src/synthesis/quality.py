"""An auditable, ordered filter cascade shared by all generators."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from difflib import SequenceMatcher

from .records import Record, group_id, normalize, partition, variants
from .tasks import TASKS

FILTERS = (
    "schema",
    "review",
    "operands",
    "split",
    "lineage",
    "prompt",
    "answer",
    "identity",
    "duplicate",
    "near_duplicate",
    "repeated_group",
)


def _similar(a: str, b: str) -> float:
    # Make the comparison symmetric by choosing a stable argument order.
    x, y = sorted((a, b))
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


class Filters:
    """Index prior rows once. Restrict fuzzy comparisons to the same semantic group."""

    def __init__(self, seen: Sequence[Record], threshold: float, *, unique: bool = False):
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("Use um limiar maior que zero e no máximo 1")
        self.threshold = threshold
        self.unique = unique
        self.by_group: dict[str, set[str]] = defaultdict(set)
        self.splits: dict[str, str] = {}
        self.by_prompt: dict[str, str] = {}
        self.reasons: Counter[str] = Counter()
        self.approved: Counter[str] = Counter()
        self.rejected: list[dict] = []
        self.draws = 0
        for record in seen:
            self.index(record)

    def index(self, r: Record) -> None:
        key = normalize(r.prompt)
        if self.splits.setdefault(r.group_id, r.split) != r.split:
            raise ValueError("O histórico contém um grupo em duas partições")
        self.by_group[r.group_id].add(key)
        self.by_prompt[key] = r.split

    def check(self, r: Record) -> str | None:
        if r.task not in TASKS or r.status == "review":
            return "review"
        if r.status == "rejected" or r.reasons:
            return "schema"
        task = TASKS[r.task]
        try:
            if task.level(r.operands) != r.difficulty:
                return "operands"
        except ValueError:
            return "operands"
        group = group_id(r.task, r.operands)
        key = normalize(r.prompt)
        if (
            group != r.group_id
            or partition(group) != r.split
            or self.splits.get(group, r.split) != r.split
            or self.by_prompt.get(key, r.split) != r.split
        ):
            return "split"
        if not r.valid_ancestors():
            return "lineage"
        allowed = variants(r)
        if r.split == "test":
            allowed.append(task.held_out.format(*r.operands))
        if key not in map(normalize, allowed):
            return "prompt"
        if r.answer != task.solve(r.operands):
            return "answer"
        if r.id != r.stable_id():
            return "identity"
        if key in self.by_prompt:
            return "duplicate"
        prior = self.by_group.get(group, ())
        if any(_similar(key, p) >= self.threshold for p in prior):
            return "near_duplicate"
        if self.unique and prior:
            return "repeated_group"
        return None

    def reject(self, row: dict, reason: str) -> None:
        subjective = reason == "review"
        self.reasons[reason] += 1
        rejected = dict(row, reasons=[reason], status="review" if subjective else "rejected")
        if subjective:
            rejected["assessment"] = "subjective"
        self.rejected.append(rejected)

    def apply(self, row: dict) -> Record | None:
        try:
            r = Record.from_dict(row)
        except (ValueError, TypeError, RecursionError):
            self.reject(row if isinstance(row, dict) else {"invalid": row}, "schema")
            return None
        if reason := self.check(r):
            self.reject(row, reason)
            return None
        self.index(r)
        self.approved[r.category] += 1
        return replace(r, status="approved")

    def stats(self, requested: dict[str, int] | None = None) -> dict:
        accepted = self.approved.total()
        remaining = accepted + len(self.rejected)
        filters = {}
        for name in FILTERS:
            filters[name] = {"before": remaining, "after": remaining - self.reasons[name]}
            remaining -= self.reasons[name]
        requested = requested or {}
        return {
            "requested": requested,
            "approved": {**dict.fromkeys(requested, 0), **self.approved},
            "deficit": {
                k: n - self.approved[k] for k, n in requested.items() if self.approved[k] < n
            },
            "accepted": accepted,
            "rejected": len(self.rejected),
            "review": self.reasons["review"],
            "filters": filters,
            "draws": self.draws,
        }


def validate(
    rows: Iterable[dict], *, seen: Sequence[Record] = (), threshold: float = 0.95
) -> tuple[list[Record], list[dict], dict]:
    filters = Filters(seen, threshold)
    records = [record for row in rows if (record := filters.apply(row)) is not None]
    return records, filters.rejected, filters.stats()
