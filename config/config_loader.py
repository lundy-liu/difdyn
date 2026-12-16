"""Typed configuration loading for DifDyn."""

from __future__ import annotations

import os
import types
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

from .validator import validate_config

ENV_PREFIX = "DIFDYN_"
ENV_SEPARATOR = "__"


@dataclass
class SimConfig:
    backend: str
    vectorized: bool
    num_envs: int
    scene: str
    dt: float
    differentiable: bool


@dataclass
class RolloutConfig:
    max_steps: int
    action_sampler: str
    write_chunk_size: int
    keep_in_memory: bool


@dataclass
class DataConfig:
    dataset_dir: str
    train_ratio: float
    num_workers: int
    prefetch_factor: int | None
    normalize: bool


@dataclass
class ModelConfig:
    backend: str
    state_dim: int
    action_dim: int
    hidden_dim: int
    num_layers: int
    use_uncertainty: bool
    encoder_type: str


@dataclass
class TrainerConfig:
    epochs: int
    batch_size: int
    optimizer: str
    lr: float
    grad_clip: float
    gradient_checkpointing: bool
    distributed: bool
    joint_rl: bool


@dataclass
class LossConfig:
    pred_mse_weight: float
    physics_residual_weight: float
    uncertainty_weight: float


@dataclass
class EvalConfig:
    open_horizon_steps: int
    report_format: str


@dataclass
class ExportConfig:
    save_format: str


@dataclass
class Config:
    sim: SimConfig
    rollout: RolloutConfig
    data: DataConfig
    model: ModelConfig
    trainer: TrainerConfig
    loss: LossConfig
    evaluator: EvalConfig
    export: ExportConfig


SECTION_TYPES: dict[str, type] = {
    "sim": SimConfig,
    "rollout": RolloutConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "trainer": TrainerConfig,
    "loss": LossConfig,
    "evaluator": EvalConfig,
    "export": ExportConfig,
}


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load configuration files. "
            "Install it with: uv pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Configuration file must contain a mapping: {path}")
    return data


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in mapping.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            result.update(_flatten(value, dotted))
        else:
            result[dotted] = value
    return result


def _normalize_overrides(overrides: Any) -> dict[str, Any]:
    if overrides is None:
        return {}
    if isinstance(overrides, Mapping):
        return _flatten(overrides)
    if isinstance(overrides, str):
        overrides = [overrides]

    result: dict[str, Any] = {}
    for item in overrides:
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(
                "CLI overrides must be 'section.field=value' strings or a mapping"
            )
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def _env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in environ.items():
        if not name.startswith(ENV_PREFIX) or ENV_SEPARATOR not in name:
            continue
        section, field_name = name[len(ENV_PREFIX) :].split(ENV_SEPARATOR, 1)
        result[f"{section.lower()}.{field_name.lower()}"] = value
    return result


def _set_path(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.strip().split(".")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Override key must be 'section.field', got {dotted_key!r}")
    section, field_name = parts
    data.setdefault(section, {})[field_name] = value


def _coerce(value: Any, annotation: Any, key: str) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType) and type(None) in args:
        inner = next(arg for arg in args if arg is not type(None))
        if value is None:
            return None
        return _coerce(value, inner, key)

    if value is None:
        raise TypeError(f"Configuration key cannot be null: {key}")

    if annotation is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes", "on"}:
                return True
            if lowered in {"false", "0", "no", "off"}:
                return False
        raise ValueError(f"Expected a boolean for {key}, got {value!r}")

    if annotation is int:
        if isinstance(value, bool):
            raise ValueError(f"Expected an integer for {key}, got {value!r}")
        return int(value)

    if annotation is float:
        return float(value)

    if annotation is str:
        return str(value)

    return value


def _build_section(cls: type, values: Mapping[str, Any], section: str) -> Any:
    hints = get_type_hints(cls)
    names = {field.name for field in fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ValueError(f"Unknown configuration keys in {section}: {', '.join(unknown)}")

    coerced: dict[str, Any] = {}
    for field in fields(cls):
        if field.name not in values:
            raise KeyError(f"Missing configuration key: {section}.{field.name}")
        coerced[field.name] = _coerce(
            values[field.name], hints[field.name], f"{section}.{field.name}"
        )
    return cls(**coerced)


def load_config(
    profile: str = "base",
    overrides: Any = None,
    *,
    config_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Load a typed configuration.

    Layers are applied in this order, later layers winning:
    base.yaml < preset profile < environment variables < explicit overrides.

    Environment variables use the form DIFDYN_SECTION__FIELD, for example
    DIFDYN_TRAINER__BATCH_SIZE=64. Explicit overrides accept either nested
    mappings, dotted keys, or 'section.field=value' strings.
    """
    directory = Path(config_dir) if config_dir is not None else Path(__file__).resolve().parent
    base = _load_yaml(directory / "base.yaml")

    if profile in (None, "", "base"):
        merged = base
    else:
        preset_path = directory / f"{profile}.yaml"
        if not preset_path.exists():
            raise FileNotFoundError(f"Unknown configuration profile: {profile}")
        merged = _deep_merge(base, _load_yaml(preset_path))

    environment = environ if environ is not None else os.environ
    layers = {**_env_overrides(environment), **_normalize_overrides(overrides)}
    for dotted_key, value in layers.items():
        _set_path(merged, dotted_key, value)

    config = Config(
        **{
            name: _build_section(cls, merged.get(name, {}), name)
            for name, cls in SECTION_TYPES.items()
        }
    )
    validate_config(config)
    return config


__all__ = [
    "Config",
    "SimConfig",
    "RolloutConfig",
    "DataConfig",
    "ModelConfig",
    "TrainerConfig",
    "LossConfig",
    "EvalConfig",
    "ExportConfig",
    "load_config",
]
