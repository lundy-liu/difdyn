"""Minimal differentiable second-order particle environment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .base_env import Action, Aux, SimEnv, State

if TYPE_CHECKING:
    from config.config_loader import Config


class ToyEnv(SimEnv):
    """Second-order particle system with a differentiable semi-implicit Euler step.

    State layout is ``[position (half), velocity (half)]`` where
    ``half = state_dim // 2``. Actions apply a generalized force to the first
    ``action_dim`` position dimensions; the remaining dimensions are passive
    and only damped.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        state_dim: int | None = None,
        action_dim: int | None = None,
        dt: float | None = None,
        mass: float = 1.0,
        damping: float = 0.1,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if config is not None:
            if state_dim is None:
                state_dim = config.model.state_dim
            if action_dim is None:
                action_dim = config.model.action_dim
            if dt is None:
                dt = config.sim.dt

        self.state_dim = 6 if state_dim is None else int(state_dim)
        self.action_dim = 2 if action_dim is None else int(action_dim)
        self.dt = 0.02 if dt is None else float(dt)
        self.mass = float(mass)
        self.damping = float(damping)
        self.device = torch.device(device) if device is not None else None
        self.dtype = dtype if dtype is not None else torch.float32
        self.validate()

    def _as_tensor(self, value: Any, name: str, expected: int) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=self.dtype, device=self.device)
        if tensor.ndim < 1 or tensor.shape[-1] != expected:
            raise ValueError(
                f"{name} must have last dimension {expected}, got shape {tuple(tensor.shape)}"
            )
        return tensor

    def reset(self) -> State:
        return torch.zeros(self.state_dim, dtype=self.dtype, device=self.device)

    def step(self, state: State, action: Action) -> State:
        with torch.no_grad():
            next_state, _ = self.differentiable_step(state, action)
        return next_state

    def differentiable_step(self, state: State, action: Action) -> tuple[State, Aux]:
        state_tensor = self._as_tensor(state, "state", self.state_dim)
        action_tensor = self._as_tensor(action, "action", self.action_dim)

        half = self.state_dim // 2
        position = state_tensor[..., :half]
        velocity = state_tensor[..., half:]

        if self.action_dim == half:
            force = action_tensor
        else:
            padding = torch.zeros(
                *velocity.shape[:-1],
                half - self.action_dim,
                dtype=velocity.dtype,
                device=velocity.device,
            )
            force = torch.cat([action_tensor, padding], dim=-1)

        acceleration = force / self.mass - self.damping * velocity
        next_velocity = velocity + self.dt * acceleration
        next_position = position + self.dt * next_velocity
        next_state = torch.cat([next_position, next_velocity], dim=-1)

        energy = 0.5 * self.mass * torch.sum(velocity * velocity, dim=-1)
        aux = {
            "acceleration": acceleration,
            "energy": energy,
        }
        return next_state, aux

    def validate(self) -> None:
        if self.state_dim < 2 or self.state_dim % 2 != 0:
            raise ValueError(
                f"toy_env requires an even state_dim >= 2, got {self.state_dim}"
            )
        if self.action_dim < 1:
            raise ValueError(
                f"toy_env requires action_dim >= 1, got {self.action_dim}"
            )
        if self.action_dim > self.state_dim // 2:
            raise ValueError(
                f"toy_env requires action_dim <= state_dim // 2 "
                f"({self.state_dim // 2}), got {self.action_dim}"
            )
        if self.dt <= 0:
            raise ValueError(f"toy_env requires dt > 0, got {self.dt}")
        if self.mass <= 0:
            raise ValueError(f"toy_env requires mass > 0, got {self.mass}")
        if self.damping < 0:
            raise ValueError(f"toy_env requires damping >= 0, got {self.damping}")


__all__ = ["ToyEnv"]
