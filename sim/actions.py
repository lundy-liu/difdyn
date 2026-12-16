"""Action samplers for DifDyn simulation environments."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from config.config_loader import Config

SUPPORTED_SAMPLERS = {"random_uniform"}

SCENE_ACTION_SPACES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "pendulum_arm.xml": ((-1.0, -1.0), (1.0, 1.0)),
}


def register_action_space(
    scene: str, low: Sequence[float], high: Sequence[float]
) -> None:
    """Register the per-dimension action bounds for a scene."""
    low_tuple = tuple(float(value) for value in low)
    high_tuple = tuple(float(value) for value in high)
    if not low_tuple or len(low_tuple) != len(high_tuple):
        raise ValueError(
            "Action space bounds must be non-empty and have the same length"
        )
    if any(lo > hi for lo, hi in zip(low_tuple, high_tuple)):
        raise ValueError("Action space lower bounds must not exceed upper bounds")
    SCENE_ACTION_SPACES[Path(scene).name] = (low_tuple, high_tuple)


def get_action_space(
    scene: str, action_dim: int | None = None
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the action bounds for a scene, optionally checking the dimension."""
    name = Path(scene).name
    if name not in SCENE_ACTION_SPACES:
        raise ValueError(
            f"Unknown action space for scene {scene!r}; "
            "register it with register_action_space()"
        )
    low, high = SCENE_ACTION_SPACES[name]
    if action_dim is not None and len(low) != action_dim:
        raise ValueError(
            f"Scene {scene!r} action space has {len(low)} dimensions, "
            f"but model.action_dim is {action_dim}"
        )
    return low, high


class ActionSampler:
    """Samples actions uniformly from a scene action space."""

    def __init__(
        self,
        name: str,
        low: Sequence[float] | torch.Tensor,
        high: Sequence[float] | torch.Tensor,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if name not in SUPPORTED_SAMPLERS:
            raise ValueError(
                f"Unsupported action sampler {name!r}; "
                f"expected one of {sorted(SUPPORTED_SAMPLERS)}"
            )
        self.name = name
        self.low = torch.as_tensor(low, dtype=dtype or torch.float32, device=device)
        self.high = torch.as_tensor(high, dtype=dtype or torch.float32, device=device)
        if self.low.ndim != 1 or self.low.shape != self.high.shape:
            raise ValueError("Action space bounds must be 1-D with matching shapes")
        if torch.any(self.low > self.high):
            raise ValueError("Action space lower bounds must not exceed upper bounds")
        self.action_dim = int(self.low.shape[0])

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> ActionSampler:
        low, high = get_action_space(config.sim.scene, config.model.action_dim)
        return cls(
            config.rollout.action_sampler,
            low,
            high,
            device=device,
            dtype=dtype,
        )

    def sample(
        self,
        batch_shape: tuple[int, ...] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample actions with shape ``(*batch_shape, action_dim)``."""
        shape = (*batch_shape, self.action_dim)
        uniform = torch.rand(
            shape,
            generator=generator,
            dtype=self.low.dtype,
            device=self.low.device,
        )
        return self.low + (self.high - self.low) * uniform


__all__ = [
    "ActionSampler",
    "SUPPORTED_SAMPLERS",
    "SCENE_ACTION_SPACES",
    "get_action_space",
    "register_action_space",
]
