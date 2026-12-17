"""Evaluation metrics for DifDyn dynamics models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from config.config_loader import Config
    from models.base import BaseDynModel
    from sim.base_env import SimEnv


def single_step_mse(
    model: BaseDynModel,
    batch: Mapping[str, Tensor],
    normalizer: Any | None = None,
) -> float:
    """Mean squared error of one-step predictions on an evaluation batch."""
    if normalizer is not None:
        batch = normalizer.transform(batch)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        pred, _ = model(batch["state"], batch["action"])
        error = F.mse_loss(pred, batch["next_state"]).item()
    model.train(was_training)
    return float(error)


def open_loop_error_curve(
    model: BaseDynModel,
    env: SimEnv,
    initial_states: Tensor,
    actions: Tensor,
    steps: int,
    normalizer: Any | None = None,
) -> list[float]:
    """Per-step autoregressive open-loop error against simulator rollouts.

    ``actions`` has shape ``(time, action_dim)`` or ``(batch, time, action_dim)``.
    The model is fed its own previous prediction at every step.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if initial_states.ndim != 2:
        raise ValueError(
            f"initial_states must have shape (batch, state_dim), got {tuple(initial_states.shape)}"
        )
    if actions.ndim == 2:
        actions = actions.unsqueeze(0).expand(
            initial_states.shape[0], -1, -1
        )
    if actions.ndim != 3 or actions.shape[1] < steps:
        raise ValueError(
            "actions must have shape (time, action_dim) or (batch, time, action_dim) "
            f"with time >= {steps}, got {tuple(actions.shape)}"
        )

    was_training = model.training
    model.eval()
    model_state = initial_states
    true_state = initial_states
    errors: list[float] = []

    with torch.no_grad():
        if normalizer is not None:
            model_state = normalizer.transform({"state": model_state})["state"]

        for step in range(steps):
            action = actions[:, step]
            model_action = (
                normalizer.transform({"action": action})["action"]
                if normalizer is not None
                else action
            )
            pred, _ = model(model_state, model_action)
            true_next = env.step(true_state, action)

            if normalizer is not None:
                raw_pred = normalizer.inverse_transform({"state": pred})["state"]
                errors.append(F.mse_loss(raw_pred, true_next).item())
                model_state = pred
            else:
                errors.append(F.mse_loss(pred, true_next).item())
                model_state = pred

            true_state = true_next

    model.train(was_training)
    return errors


def open_loop_rollout_error(
    model: BaseDynModel,
    env: SimEnv,
    initial_states: Tensor,
    actions: Tensor,
    steps: int,
    normalizer: Any | None = None,
) -> float:
    """Mean autoregressive open-loop error over ``steps``."""
    errors = open_loop_error_curve(
        model, env, initial_states, actions, steps, normalizer
    )
    return sum(errors) / len(errors)


def _as_sequence(states: Tensor) -> Tensor:
    if states.ndim == 2:
        return states.unsqueeze(0)
    if states.ndim != 3:
        raise ValueError(
            f"states must have shape (batch, time, dim) or (time, dim), got {tuple(states.shape)}"
        )
    return states


def _default_contact_fn(state: Tensor) -> Tensor:
    return (state[..., -1] >= 0).float()


def contact_event_error(
    true_states: Tensor,
    pred_states: Tensor,
    contact_fn: Callable[[Tensor], Tensor] | None = None,
) -> float:
    """Absolute difference of the first contact-switch timestep.

    Returns 0 when neither sequence switches, and the full horizon when only
    one sequence switches. A contact switch is a change in the indicator
    returned by ``contact_fn``; the default indicator checks the sign of the
    last state dimension.
    """
    true_states = _as_sequence(true_states)
    pred_states = _as_sequence(pred_states)
    if true_states.shape != pred_states.shape:
        raise ValueError(
            f"State shapes must match, got {tuple(true_states.shape)} and {tuple(pred_states.shape)}"
        )

    indicator = contact_fn or _default_contact_fn
    true_flags = torch.stack(
        [indicator(true_states[:, step]) for step in range(true_states.shape[1])],
        dim=1,
    )
    pred_flags = torch.stack(
        [indicator(pred_states[:, step]) for step in range(pred_states.shape[1])],
        dim=1,
    )

    horizon = true_states.shape[1]
    differences: list[float] = []
    for batch_index in range(true_states.shape[0]):
        true_events = torch.nonzero(
            torch.diff(true_flags[batch_index]) != 0
        ).flatten()
        pred_events = torch.nonzero(
            torch.diff(pred_flags[batch_index]) != 0
        ).flatten()

        if true_events.numel() == 0 and pred_events.numel() == 0:
            differences.append(0.0)
        elif true_events.numel() == 0 or pred_events.numel() == 0:
            differences.append(float(horizon))
        else:
            differences.append(
                abs(int(true_events[0].item()) - int(pred_events[0].item()))
            )

    return sum(differences) / len(differences)


def uncertainty_calibration(
    error: Tensor, uncertainty: Tensor, num_bins: int = 10
) -> float:
    """Binned alignment between predicted variance and squared error."""
    if error.shape != uncertainty.shape:
        raise ValueError(
            f"error and uncertainty must have the same shape, got {tuple(error.shape)} and {tuple(uncertainty.shape)}"
        )
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    squared_error = error.detach().reshape(-1).pow(2)
    variance = uncertainty.detach().reshape(-1).pow(2)
    if variance.numel() == 0:
        raise ValueError("Cannot calibrate empty predictions")

    edges = torch.unique(
        torch.quantile(variance, torch.linspace(0, 1, num_bins + 1))
    )
    gaps: list[float] = []
    for index in range(len(edges) - 1):
        if index == len(edges) - 2:
            mask = (variance >= edges[index]) & (variance <= edges[index + 1])
        else:
            mask = (variance >= edges[index]) & (variance < edges[index + 1])
        if not mask.any():
            continue
        mean_variance = variance[mask].mean()
        mean_error = squared_error[mask].mean()
        gaps.append(abs(mean_variance.item() - mean_error.item()))

    return sum(gaps) / len(gaps) if gaps else 0.0


__all__ = [
    "single_step_mse",
    "open_loop_error_curve",
    "open_loop_rollout_error",
    "contact_event_error",
    "uncertainty_calibration",
]
