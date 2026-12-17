"""Small temporal Transformer dynamics backbone for DifDyn."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import BaseDynModel

if TYPE_CHECKING:
    from config.config_loader import Config


class TransformerDyn(BaseDynModel):
    """Compact Transformer over the current state-action pair.

    A learned query token attends to the state-action token and produces the
    next-state delta and uncertainty. This stays within the low-dimensional
    state setting of the MVP.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        state_dim: int | None = None,
        action_dim: int | None = None,
        hidden_dim: int | None = None,
        num_layers: int | None = None,
        dt: float | None = None,
        use_uncertainty: bool | None = None,
        nhead: int = 4,
    ) -> None:
        super().__init__()

        if config is not None:
            if state_dim is None:
                state_dim = config.model.state_dim
            if action_dim is None:
                action_dim = config.model.action_dim
            if hidden_dim is None:
                hidden_dim = config.model.hidden_dim
            if num_layers is None:
                num_layers = config.model.num_layers
            if dt is None:
                dt = config.sim.dt
            if use_uncertainty is None:
                use_uncertainty = config.model.use_uncertainty

        self.state_dim = 6 if state_dim is None else int(state_dim)
        self.action_dim = 2 if action_dim is None else int(action_dim)
        self.hidden_dim = 128 if hidden_dim is None else int(hidden_dim)
        self.num_layers = 2 if num_layers is None else int(num_layers)
        self.dt = 0.02 if dt is None else float(dt)
        self.use_uncertainty = (
            True if use_uncertainty is None else bool(use_uncertainty)
        )
        self.nhead = int(nhead)
        self.validate()

        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.nhead,
            dim_feedforward=self.hidden_dim * 2,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=self.num_layers)
        self.input_proj = nn.Linear(
            self.state_dim + self.action_dim, self.hidden_dim
        )
        self.query_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        nn.init.normal_(self.query_token, std=0.02)
        self.field_head = nn.Linear(self.hidden_dim, self.state_dim)
        if self.use_uncertainty:
            self.uncertainty_head = nn.Linear(self.hidden_dim, self.state_dim)

    def validate(self) -> None:
        if self.state_dim < 1 or self.action_dim < 1:
            raise ValueError(
                "state_dim and action_dim must be positive, "
                f"got {self.state_dim} and {self.action_dim}"
            )
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.nhead < 1 or self.hidden_dim % self.nhead != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by nhead={self.nhead}"
            )
        if self.dt <= 0:
            raise ValueError(f"dt must be > 0, got {self.dt}")

    def forward(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        if state.ndim != 2 or action.ndim != 2:
            raise ValueError(
                "TransformerDyn expects 2-D state and action tensors; "
                f"got {tuple(state.shape)} and {tuple(action.shape)}"
            )
        if state.shape[-1] != self.state_dim:
            raise ValueError(
                f"state last dimension must be {self.state_dim}, got {state.shape[-1]}"
            )
        if action.shape[-1] != self.action_dim:
            raise ValueError(
                f"action last dimension must be {self.action_dim}, got {action.shape[-1]}"
            )

        inputs = torch.cat([state, action], dim=-1)
        tokens = self.input_proj(inputs).unsqueeze(1)
        query = self.query_token.expand(state.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([query, tokens], dim=1))
        features = encoded[:, 0, :]

        next_state = state + self.dt * self.field_head(features)
        if self.use_uncertainty:
            uncertainty = F.softplus(self.uncertainty_head(features)) + 1e-4
        else:
            uncertainty = torch.ones_like(next_state)
        return next_state, uncertainty


__all__ = ["TransformerDyn"]
