"""Combined self-supervised losses for DifDyn dynamics training."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from config.config_loader import Config
    from sim.base_env import SimEnv

LossFn = Callable[[Mapping[str, Tensor], Tensor, Tensor, dict[str, Any]], Tensor]


def _pred_mse(
    batch: Mapping[str, Tensor],
    pred: Tensor,
    uncertainty: Tensor,
    context: dict[str, Any],
) -> Tensor:
    return F.mse_loss(pred, batch["next_state"])


def _implied_acceleration(
    state: Tensor, pred: Tensor, dt: float, expected_dim: int
) -> Tensor:
    state_dim = state.shape[-1]
    if expected_dim == state_dim // 2:
        velocity = state[..., state_dim // 2 :]
        return (pred[..., state_dim // 2 :] - velocity) / dt
    if expected_dim == state_dim:
        return (pred - state) / dt
    raise ValueError(
        f"Physics residual has last dimension {expected_dim}, expected "
        f"{state_dim // 2} or {state_dim}"
    )


def _physics_residual(
    batch: Mapping[str, Tensor],
    pred: Tensor,
    uncertainty: Tensor,
    context: dict[str, Any],
) -> Tensor:
    env = context.get("env")
    normalizer = context.get("normalizer")

    state = batch["state"]
    action = batch["action"]
    pred_state = pred
    if normalizer is not None:
        raw = normalizer.inverse_transform(
            {"state": state, "action": action, "next_state": pred_state}
        )
        state = raw["state"]
        action = raw["action"]
        pred_state = raw["next_state"]

    if env is not None:
        with torch.no_grad():
            _, aux = env.differentiable_step(state, action)
        if "acceleration" not in aux:
            raise KeyError("Environment aux must provide 'acceleration'")
        expected = aux["acceleration"]
    else:
        if "physics_residual" not in batch:
            raise KeyError("Batch must provide 'physics_residual' when no env is given")
        expected = batch["physics_residual"]

    implied = _implied_acceleration(
        state, pred_state, context["dt"], expected.shape[-1]
    )
    return F.mse_loss(implied, expected)


def _uncertainty_nll(
    batch: Mapping[str, Tensor],
    pred: Tensor,
    uncertainty: Tensor,
    context: dict[str, Any],
) -> Tensor:
    error = pred - batch["next_state"]
    std = uncertainty.clamp_min(1e-6)
    return (0.5 * (error.pow(2) / std.pow(2) + 2.0 * torch.log(std))).mean()


LOSS_REGISTRY: dict[str, LossFn] = {
    "pred_mse": _pred_mse,
    "physics_residual": _physics_residual,
    "uncertainty_nll": _uncertainty_nll,
}


def register_loss(name: str, fn: LossFn | None = None) -> LossFn | Callable[[LossFn], LossFn]:
    """Register a loss component under ``name``.

    Can be used directly as ``register_loss(name, fn)`` or as a decorator
    ``@register_loss(name)``.
    """
    if fn is None:
        def decorator(loss_fn: LossFn) -> LossFn:
            LOSS_REGISTRY[name] = loss_fn
            return loss_fn

        return decorator

    LOSS_REGISTRY[name] = fn
    return fn


class CombinedLoss(nn.Module):
    """Weighted sum of prediction, physics, and uncertainty losses."""

    def __init__(
        self,
        config: Config,
        *,
        env: SimEnv | None = None,
        normalizer: Any | None = None,
        extra_losses: Mapping[str, tuple[float, LossFn]] | None = None,
    ) -> None:
        super().__init__()
        self.context: dict[str, Any] = {
            "config": config,
            "env": env,
            "normalizer": normalizer,
            "dt": config.sim.dt,
        }
        self.components: dict[str, tuple[float, LossFn]] = {
            "pred_mse": (float(config.loss.pred_mse_weight), LOSS_REGISTRY["pred_mse"]),
            "physics_residual": (
                float(config.loss.physics_residual_weight),
                LOSS_REGISTRY["physics_residual"],
            ),
            "uncertainty_nll": (
                float(config.loss.uncertainty_weight),
                LOSS_REGISTRY["uncertainty_nll"],
            ),
        }
        if extra_losses:
            for name, (weight, fn) in extra_losses.items():
                self.components[name] = (float(weight), fn)

    def forward(
        self,
        batch: Mapping[str, Tensor],
        next_state_pred: Tensor,
        uncertainty: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        parts: dict[str, Tensor] = {}
        for name, (weight, fn) in self.components.items():
            parts[name] = weight * fn(batch, next_state_pred, uncertainty, self.context)
        total = torch.stack(list(parts.values())).sum()
        return total, parts


__all__ = ["CombinedLoss", "LOSS_REGISTRY", "register_loss"]
