"""Streaming trajectory rollout for DifDyn simulation environments."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import torch

from runtime import OutOfMemoryGuidanceError, is_oom_error, oom_guidance

from .actions import ActionSampler
from .base_env import Action, Aux, SimEnv, State

if TYPE_CHECKING:
    from config.config_loader import Config


DEFAULT_MAX_ABS_STATE = 1e6


def _extract_physics_residual(aux: Mapping[str, Any]) -> Any:
    for key in ("physics_residual", "residual", "acceleration"):
        if key in aux:
            return aux[key]
    raise KeyError(
        "Environment aux must provide 'physics_residual', 'residual', or 'acceleration'"
    )


def _is_exploded(value: Any, limit: float) -> bool:
    tensor = torch.as_tensor(value).detach()
    if tensor.numel() == 0:
        return False
    return not bool(torch.isfinite(tensor).all()) or bool(
        tensor.abs().max() > limit
    )


class RolloutGenerator:
    """Generates trajectories step by step and yields them in bounded chunks.

    Each yielded chunk is a mapping with tensors:
    ``timestep``, ``state``, ``action``, ``next_state``, and ``physics_residual``.
    Only one chunk is held in memory at a time.
    """

    def __init__(
        self,
        config: Config,
        env: SimEnv,
        sampler: ActionSampler | None = None,
        *,
        max_abs_state: float = DEFAULT_MAX_ABS_STATE,
    ) -> None:
        if max_abs_state <= 0:
            raise ValueError(
                f"max_abs_state must be positive, got {max_abs_state}"
            )
        if config.sim.vectorized:
            raise NotImplementedError(
                "Vectorized rollout is reserved and not implemented in the MVP; "
                "set sim.vectorized to false or implement vectorized_step in the backend."
            )

        if config.rollout.max_steps < 1:
            raise ValueError(
                f"rollout.max_steps must be >= 1, got {config.rollout.max_steps}"
            )
        if config.rollout.write_chunk_size < 1:
            raise ValueError(
                "rollout.write_chunk_size must be >= 1, "
                f"got {config.rollout.write_chunk_size}"
            )

        self.config = config
        self.env = env
        self.max_steps = config.rollout.max_steps
        self.chunk_size = config.rollout.write_chunk_size
        self.max_abs_state = float(max_abs_state)
        self.sampler = sampler if sampler is not None else ActionSampler.from_config(config)

        env_action_dim = getattr(env, "action_dim", None)
        if env_action_dim is not None and env_action_dim != self.sampler.action_dim:
            raise ValueError(
                f"Environment action_dim={env_action_dim} does not match "
                f"sampler action_dim={self.sampler.action_dim}"
            )

    def generate(
        self,
        num_trajectories: int = 1,
        *,
        seed: int | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        if num_trajectories < 1:
            raise ValueError(
                f"num_trajectories must be >= 1, got {num_trajectories}"
            )

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.sampler.low.device)
            generator.manual_seed(seed)

        try:
            for trajectory_index in range(num_trajectories):
                yield from self._generate_trajectory(generator, trajectory_index)
        except Exception as exc:
            if is_oom_error(exc):
                raise OutOfMemoryGuidanceError(oom_guidance(self.config)) from exc
            raise

    def _generate_trajectory(
        self, generator: torch.Generator | None, trajectory_index: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        state: State = self.env.reset()
        if _is_exploded(state, self.max_abs_state):
            warnings.warn(
                f"Numerical explosion in trajectory {trajectory_index} at reset; "
                "skipping the trajectory.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        timesteps: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        next_states: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []

        for step in range(self.max_steps):
            action: Action = self.sampler.sample(generator=generator)
            with torch.no_grad():
                next_state, aux = self.env.differentiable_step(state, action)
            residual = _extract_physics_residual(aux)

            if _is_exploded(next_state, self.max_abs_state) or _is_exploded(
                residual, self.max_abs_state
            ):
                warnings.warn(
                    f"Numerical explosion in trajectory {trajectory_index} at step "
                    f"{step}; truncating after {len(states)} valid steps "
                    f"(limit={self.max_abs_state:g}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if states:
                    yield self._build_chunk(
                        timesteps, states, actions, next_states, residuals
                    )
                return

            timesteps.append(
                torch.tensor(step, dtype=torch.long, device=action.device)
            )
            states.append(state)
            actions.append(action)
            next_states.append(next_state)
            residuals.append(residual)
            state = next_state

            if len(states) == self.chunk_size:
                yield self._build_chunk(
                    timesteps, states, actions, next_states, residuals
                )
                timesteps, states, actions, next_states, residuals = (
                    [],
                    [],
                    [],
                    [],
                    [],
                )

        if states:
            yield self._build_chunk(timesteps, states, actions, next_states, residuals)

    @staticmethod
    def _build_chunk(
        timesteps: list[torch.Tensor],
        states: list[torch.Tensor],
        actions: list[torch.Tensor],
        next_states: list[torch.Tensor],
        residuals: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {
            "timestep": torch.stack(timesteps),
            "state": torch.stack(states),
            "action": torch.stack(actions),
            "next_state": torch.stack(next_states),
            "physics_residual": torch.stack(residuals),
        }


__all__ = ["RolloutGenerator"]
