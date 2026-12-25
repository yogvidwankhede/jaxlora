"""Run configuration: frozen dataclasses loaded from TOML."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from typing import Any, TypeVar

from .data_tasks import TASKS
from .model import ALL_TARGETS, METHODS

SCALINGS = {"lora": lambda alpha, rank: alpha / rank, "rslora": lambda alpha, rank: alpha / rank ** 0.5}
# Fields added after results were committed. At these defaults they are left out of the fingerprint.
ADDED_LATER = {("model", "scaling"): "lora", ("data", "task"): "sst2"}


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    name: str = "distilbert-base-uncased"
    revision: str = "main"
    method: str = "lora"
    rank: int = 8
    alpha: float = 16.0
    targets: tuple[str, ...] = ("q_lin", "v_lin")
    scaling: str = "lora"  # alpha / rank, or "rslora": alpha / sqrt(rank) (Kalajdzievski, 2023)

    @property
    def scale(self) -> float:
        return SCALINGS[self.scaling](self.alpha, self.rank)


@dataclasses.dataclass(frozen=True)
class DataConfig:
    task: str = "sst2"  # a key of data_tasks.TASKS
    train_size: int = 0  # 0 means every training row
    max_length: int = 64
    eval_split: str = "validation"  # or "dev": the held-out tail of the training split
    dev_size: int = 4000
    # Pad each batch to the smallest of these that fits it.
    buckets: tuple[int, ...] = (16, 32, 64)
    # Sort by length inside windows of this many batches (0 keeps the shuffled order).
    group_window: int = 50


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    epochs: int = 1
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    schedule: str = "linear"  # linear warmup then linear decay, or "constant"
    warmup_fraction: float = 0.1
    checkpoint_every: int = 0


@dataclasses.dataclass(frozen=True)
class Config:
    name: str = "run"
    seed: int = 0
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)

    def fingerprint(self) -> str:
        """Identifies everything that changes a run's trajectory."""
        values = dataclasses.asdict(self)
        del values["name"], values["train"]["checkpoint_every"]
        for (section, key), default in ADDED_LATER.items():
            if values[section][key] == default:
                del values[section][key]
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


T = TypeVar("T", ModelConfig, DataConfig, TrainConfig)


def _section(cls: type[T], values: dict[str, Any]) -> T:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        default = fields[key].default
        if isinstance(default, tuple):
            value = tuple(value)
        elif isinstance(default, float) and isinstance(value, int):
            value = float(value)
        if type(value) is not type(default):
            raise ValueError(f"{key} should be {type(default).__name__}, got {value!r}")
        kwargs[key] = value
    return cls(**kwargs)


def from_dict(raw: dict[str, Any]) -> Config:
    unknown = set(raw) - {"name", "seed", "model", "data", "train"}
    if unknown:
        raise ValueError(f"unknown top-level keys: {sorted(unknown)}")
    config = Config(
        name=raw.get("name", "run"),
        seed=raw.get("seed", 0),
        model=_section(ModelConfig, raw.get("model", {})),
        data=_section(DataConfig, raw.get("data", {})),
        train=_section(TrainConfig, raw.get("train", {})),
    )
    m, d = config.model, config.data
    if m.method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    if m.scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {sorted(SCALINGS)}")
    if d.task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}")
    if m.rank < 1:
        raise ValueError("rank must be positive")
    if not m.targets or set(m.targets) - set(ALL_TARGETS):
        raise ValueError(f"targets must be a non-empty subset of {ALL_TARGETS}")
    if d.eval_split not in ("validation", "dev"):
        raise ValueError("eval_split must be validation or dev")
    if not d.buckets or list(d.buckets) != sorted(d.buckets) or d.buckets[-1] != d.max_length:
        raise ValueError("buckets must increase and end at max_length")
    if config.train.schedule not in ("linear", "constant"):
        raise ValueError("schedule must be linear or constant")
    return config


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if both else value
    return out


def load(path: str) -> list[Config]:
    """A file is either one run, or a sweep: [base], [[run]] overrides and `seeds`."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    if "run" not in raw:
        return [from_dict(raw)]
    base, seeds = raw.get("base", {}), raw.get("seeds", [0])
    configs = [from_dict(_merge(base, {**run, "seed": seed})) for seed in seeds for run in raw["run"]]
    names = [(c.name, c.seed) for c in configs]
    if len(set(names)) != len(names):
        raise ValueError("run names must be unique")
    return configs
