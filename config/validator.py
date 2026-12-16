"""Startup validation for DifDyn configuration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config_loader import Config

SUPPORTED_BACKENDS = {"genesis", "brax", "difftaichi", "toy"}
VECTORIZED_BACKENDS: set[str] = set()

SCENE_DIMENSIONS: dict[str, tuple[int, int]] = {
    "pendulum_arm.xml": (6, 2),
}


def register_scene(name: str, state_dim: int, action_dim: int) -> None:
    """Register the expected dimensions of a scene definition."""
    SCENE_DIMENSIONS[Path(name).name] = (state_dim, action_dim)


def _validate_backend(config: Config) -> None:
    backend = config.sim.backend
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported simulation backend {backend!r}; "
            f"expected one of {sorted(SUPPORTED_BACKENDS)}"
        )

    if config.sim.vectorized and backend not in VECTORIZED_BACKENDS:
        supported = ", ".join(sorted(VECTORIZED_BACKENDS)) or "none"
        raise ValueError(
            f"Backend {backend!r} does not support vectorized rollout. "
            f"Vectorized-capable backends: {supported}. "
            "Vectorized rollout is reserved and not implemented in the MVP."
        )


def _validate_dimensions(config: Config) -> None:
    for name, value in (
        ("state_dim", config.model.state_dim),
        ("action_dim", config.model.action_dim),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"model.{name} must be a positive integer, got {value!r}")

    scene = Path(config.sim.scene).name
    expected = SCENE_DIMENSIONS.get(scene)
    if expected is None:
        return

    expected_state, expected_action = expected
    if config.model.state_dim != expected_state:
        raise ValueError(
            f"model.state_dim={config.model.state_dim} does not match scene "
            f"{scene!r}; expected {expected_state}"
        )
    if config.model.action_dim != expected_action:
        raise ValueError(
            f"model.action_dim={config.model.action_dim} does not match scene "
            f"{scene!r}; expected {expected_action}"
        )


def _validate_data(config: Config) -> None:
    if config.data.num_workers < 0:
        raise ValueError(
            f"data.num_workers must be non-negative, got {config.data.num_workers!r}"
        )
    if config.data.num_workers > 0 and config.data.prefetch_factor is None:
        raise ValueError("data.prefetch_factor must be set when data.num_workers > 0")

    ratio = config.data.train_ratio
    if not 0 < ratio < 1:
        raise ValueError(f"data.train_ratio must be in (0, 1), got {ratio!r}")


def _validate_reserved(config: Config) -> None:
    reserved = (
        (config.trainer.distributed, "trainer.distributed", "trainer.distributed"),
        (config.trainer.joint_rl, "trainer.joint_rl", "trainer.joint_rl"),
        (config.model.encoder_type != "none", "model.encoder_type", "models.encoder"),
        (config.model.backend == "diffusion", "model.backend", "models.diffusion_dyn"),
    )
    for enabled, key, module in reserved:
        if enabled:
            raise NotImplementedError(
                f"{key} is reserved and not implemented; missing module: {module}"
            )


def validate_config(config: Config) -> None:
    """Validate a configuration at startup, before any training begins."""
    _validate_backend(config)
    _validate_dimensions(config)
    _validate_data(config)
    _validate_reserved(config)


__all__ = ["validate_config", "register_scene"]
