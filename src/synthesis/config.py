"""Validated budgets shared by CLI, runner and saved configurations."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .io import read_yaml
from .model import ModelConfig
from .options import POLICIES, PROFILES
from .tasks import CATEGORIES


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...] = (42,)
    profile: str = "cpu"
    policy: str = "adaptive"
    warm_per_group: int = 16
    validation_per_group: int = 8
    test_per_group: int = 12
    new_per_round: int = 144
    warm_tokens: int = 2048
    round_tokens: int = 2048
    rounds: int = 2
    patience: int = 0
    uniform_mix: float = 0.2
    replay: float = 0.25
    threshold: float = 0.95
    max_attempts: int = 100
    max_seconds: int = 600
    save_every: int = 50
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self):
        if self.profile not in PROFILES or self.policy not in POLICIES:
            raise ValueError(f"Use profile em {PROFILES} e policy em {POLICIES}.")
        if (
            not isinstance(self.seeds, tuple)
            or not 1 <= len(self.seeds) <= 100
            or any(type(s) is not int or not 0 <= s < 2**31 for s in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("seeds deve listar de 1 a 100 inteiros distintos entre 0 e 2³¹−1.")
        limits = {
            "warm_per_group": (1, 100_000 // len(CATEGORIES)),
            "validation_per_group": (1, 100_000 // len(CATEGORIES)),
            "test_per_group": (1, 100_000 // len(CATEGORIES)),
            "new_per_round": (len(CATEGORIES), 100_000),
            "warm_tokens": (1, 10**9),
            "round_tokens": (1, 10**9),
            "rounds": (1, 100),
            "patience": (0, 100),
            "max_attempts": (1, 1000),
            "max_seconds": (1, 604800),
            "save_every": (0, 10**6),
        }
        for key, (low, high) in limits.items():
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} deve ser inteiro entre {low} e {high}.")
        for key in ("uniform_mix", "threshold", "replay"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{key} deve estar entre 0 e 1.")
        if self.replay == 1 or self.threshold == 0:
            raise ValueError("Use replay < 1 e threshold > 0.")

    def to_dict(self) -> dict:
        return {**asdict(self), "seeds": list(self.seeds)}

    @classmethod
    def parse(cls, data: dict):
        values = data.copy()
        raw = values.pop("model", {})
        if not isinstance(raw, dict):
            raise ValueError("model deve ser um mapeamento.")
        if "seeds" in values:
            if not isinstance(values["seeds"], list):
                raise ValueError("Use uma lista para seeds.")
            values["seeds"] = tuple(values["seeds"])
        try:
            return cls(**values, model=ModelConfig(**raw))
        except TypeError as exc:
            raise ValueError(f"Configuração incompatível: {exc}") from exc


def load_config(path: Path | None, **overrides) -> Config:
    data = read_yaml(path) if path else {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Config.parse(data)
