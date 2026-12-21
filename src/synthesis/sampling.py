"""Sampling policies only observe validation counts, never examples or final results."""

import math
import random
from collections.abc import Mapping, Sequence
from typing import Protocol

Counts = Mapping[str, Mapping[str, int | float]]


class SamplingPolicy(Protocol):
    def __call__(self, validation: Counts, mix: float) -> dict[str, float]: ...


def uniform(validation: Counts, mix: float = 0.2) -> dict[str, float]:
    return {key: 1 / len(validation) for key in sorted(validation)}


def adaptive(validation: Counts, mix: float = 0.2) -> dict[str, float]:
    rates = {}
    if not 0 <= mix <= 1:
        raise ValueError("A mistura deve estar entre 0 e 1.")
    for key, scores in sorted(validation.items()):
        n, correct = scores["n"], scores["correct"]
        if not 0 <= correct <= n:
            raise ValueError("Contagens de validação inválidas.")
        rates[key] = (n - correct + 1) / (n + 2)
    total = math.fsum(rates.values())
    return {k: (1 - mix) * rate / total + mix / len(rates) for k, rate in rates.items()}


POLICIES: dict[str, SamplingPolicy] = {"uniform": uniform, "adaptive": adaptive}


def allocate(probs: Mapping[str, float], count: int, seed: int) -> dict[str, int]:
    """Largest remainders, with seeded tie breaking and coverage if feasible."""
    if count < len(probs):
        raise ValueError(
            f"new_per_round precisa ser pelo menos {len(probs)} para cobrir os grupos."
        )
    rng = random.Random(seed)
    expected = {k: count * p for k, p in sorted(probs.items())}
    result = {k: max(1, math.floor(n)) for k, n in expected.items()}
    while sum(result.values()) > count:
        key = max(
            (k for k in result if result[k] > 1),
            key=lambda k: (result[k] - expected[k], rng.random()),
        )
        result[key] -= 1
    order = sorted(result, key=lambda k: (result[k] - expected[k], rng.random()))
    for key in order[: count - sum(result.values())]:
        result[key] += 1
    return result


def replay_indices(history: Sequence, fresh: int, fraction: float, seed: int) -> list[int]:
    count = min(len(history), round(fresh * fraction / (1 - fraction)))
    return random.Random(seed).sample(range(len(history)), count)
