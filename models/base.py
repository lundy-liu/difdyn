"""Unified interface for DifDyn dynamics models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor, nn


class BaseDynModel(nn.Module, ABC):
    """Base class for all dynamics backbones.

    Subclasses map a state and an action to a predicted next state and an
    uncertainty estimate. Trainers and evaluators depend only on this contract,
    so backbones can be swapped through the model factory.
    """

    @abstractmethod
    def forward(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(next_state_pred, uncertainty)``.

        ``state`` has last dimension ``state_dim`` and ``action`` has last
        dimension ``action_dim``. ``next_state_pred`` has the same shape as
        ``state``. ``uncertainty`` is non-negative and has a matching batch.
        """
        ...


__all__ = ["BaseDynModel"]
