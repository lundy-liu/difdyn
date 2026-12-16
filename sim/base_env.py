"""Abstract interface for differentiable simulation environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

State = Any
Action = Any
Aux = dict[str, Any]


class SimEnv(ABC):
    """Base class for differentiable simulation environments.

    Subclasses define a concrete scene and physics step. Upper layers
    (rollout, data pipeline, trainer, evaluator) interact only through this
    interface, so switching simulator backends does not change them.
    """

    @abstractmethod
    def reset(self) -> State:
        """Return an initial state for a new trajectory."""

    @abstractmethod
    def step(self, state: State, action: Action) -> State:
        """Advance one step without requiring gradient tracking."""

    @abstractmethod
    def differentiable_step(self, state: State, action: Action) -> tuple[State, Aux]:
        """Advance one step while keeping the autograd graph intact.

        Returns the next state and auxiliary values such as physics residuals.
        The output must stay differentiable with respect to state and action.
        """

    @abstractmethod
    def validate(self) -> None:
        """Check physical parameters and configuration; raise on invalid input."""

    def vectorized_step(self, states: State, actions: Action) -> tuple[State, Aux]:
        """Reserved interface for parallel rollout; not implemented in the MVP."""
        raise NotImplementedError(
            "Vectorized rollout is reserved and not implemented in the MVP. "
            "Implement vectorized_step before enabling sim.vectorized."
        )


__all__ = ["SimEnv", "State", "Action", "Aux"]
