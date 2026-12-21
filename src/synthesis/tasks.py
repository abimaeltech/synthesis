"""Pure task definitions. No model, network, locale or global RNG dependency."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from random import Random

Operands = tuple[str, ...]
Generator = Callable[[Random, str], Operands]
Verifier = Callable[[Operands], str]
Metric = Callable[[str, str], bool]
LEVELS = ("easy", "medium", "hard")


def exact(expected: str, prediction: str) -> bool:
    """Preserve meaningful leading zeroes and internal spaces."""
    return unicodedata.normalize("NFC", prediction.strip()) == expected


@dataclass(frozen=True)
class Task:
    draw: Generator
    level: Callable[[Operands], str]
    solve: Verifier
    canonical: Callable[[Operands], Operands]
    templates: tuple[str, ...]
    held_out: str
    metric: Metric = exact


_RANGES = ((0, 99), (100, 999), (1000, 9999))
_LENGTHS = (4, 6, 8)


def _numbers(rng: Random, level: str) -> Operands:
    bounds = _RANGES[LEVELS.index(level)]
    return str(rng.randint(*bounds)), str(rng.randint(*bounds))


def _pair(rng: Random, level: str) -> Operands:
    a, b = _numbers(rng, level)
    # Keep equality represented even on the largest range.
    return a, a if rng.random() < 0.1 else b


def _number_level(args: Operands) -> str:
    if len(args) != 2 or not all(re.fullmatch("0|[1-9][0-9]{0,3}", n) for n in args):
        raise ValueError("Operandos inteiros inválidos")
    for level, (lo, hi) in zip(LEVELS, _RANGES, strict=True):
        if all(lo <= int(n) <= hi for n in args):
            return level
    raise ValueError("Operandos de faixas incompatíveis")


def _unordered(args: Operands) -> Operands:
    return tuple(sorted(args, key=int))


def _compare(args: Operands) -> str:
    a, b = map(int, args)
    return "<" if a < b else ">" if a > b else "="


def _sequence(rng: Random, level: str) -> Operands:
    n = _LENGTHS[LEVELS.index(level)]
    return (f"{rng.randrange(10**n):0{n}d}",)


def _sequence_level(args: Operands) -> str:
    if len(args) != 1 or not re.fullmatch("[0-9]+", args[0]):
        raise ValueError("Sequência inválida")
    return LEVELS[_LENGTHS.index(len(args[0]))]


TASKS = {
    "sum": Task(
        _numbers,
        _number_level,
        lambda a: str(sum(map(int, a))),
        _unordered,
        ("Quanto é {} + {}?", "Some {} e {}.", "Calcule {} + {}."),
        "Qual a soma de {} e {}?",
    ),
    "compare": Task(
        _pair,
        _number_level,
        _compare,
        _unordered,
        ("Compare {} e {}.", "{} ? {} (<, =, >)", "Use <, = ou > em {} ? {}."),
        "Que sinal liga {} a {}?",
    ),
    "reverse": Task(
        _sequence,
        _sequence_level,
        lambda a: a[0][::-1],
        tuple,
        (
            "Inverta {}.",
            "Inverta os dígitos de {}.",
            "{} ao contrário.",
        ),
        "Leia {} de trás para frente.",
    ),
}

CATEGORIES = tuple(f"{name}:{level}" for name in TASKS for level in LEVELS)
