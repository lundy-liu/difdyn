"""State and action normalization for DifDyn trajectories."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import torch

if TYPE_CHECKING:
    from config.config_loader import Config

STATE_KEYS = ("state", "next_state")
ACTION_KEYS = ("action",)


def _to_float64(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    return array.astype(np.float64, copy=False)


class Normalizer:
    """Standardizes state and action tensors with training-set statistics."""

    def __init__(self, *, enabled: bool = True, eps: float = 1e-6) -> None:
        self.enabled = bool(enabled)
        self.eps = float(eps)
        self.state_mean: torch.Tensor | None = None
        self.state_var: torch.Tensor | None = None
        self.action_mean: torch.Tensor | None = None
        self.action_var: torch.Tensor | None = None

    @classmethod
    def from_config(cls, config: Config) -> Normalizer:
        return cls(enabled=config.data.normalize)

    @property
    def is_fitted(self) -> bool:
        return (
            self.state_mean is not None
            and self.state_var is not None
            and self.action_mean is not None
            and self.action_var is not None
        )

    def fit_from_chunks(self, chunks: Iterable[Mapping[str, Any]]) -> Normalizer:
        if not self.enabled:
            return self

        state_sum: np.ndarray | None = None
        state_sumsq: np.ndarray | None = None
        action_sum: np.ndarray | None = None
        action_sumsq: np.ndarray | None = None
        state_count = 0
        action_count = 0

        for chunk in chunks:
            state = _to_float64(chunk["state"])
            action = _to_float64(chunk["action"])
            if state.ndim != 2 or action.ndim != 2:
                raise ValueError(
                    "state and action must be 2-D arrays with shape (rows, dim)"
                )
            if state.shape[0] != action.shape[0]:
                raise ValueError("state and action must have the same number of rows")
            if state.shape[0] == 0:
                continue

            if state_sum is None:
                state_sum = np.zeros(state.shape[1], dtype=np.float64)
                state_sumsq = np.zeros(state.shape[1], dtype=np.float64)
                action_sum = np.zeros(action.shape[1], dtype=np.float64)
                action_sumsq = np.zeros(action.shape[1], dtype=np.float64)
            elif state.shape[1] != state_sum.shape[0] or action.shape[1] != action_sum.shape[0]:
                raise ValueError("Chunks have inconsistent state or action dimensions")

            state_sum += state.sum(axis=0)
            state_sumsq += (state * state).sum(axis=0)
            action_sum += action.sum(axis=0)
            action_sumsq += (action * action).sum(axis=0)
            state_count += state.shape[0]
            action_count += action.shape[0]

        if state_count == 0 or action_count == 0:
            raise ValueError("No samples found to fit normalizer")

        state_mean = state_sum / state_count
        state_var = np.maximum(state_sumsq / state_count - state_mean * state_mean, 0.0)
        action_mean = action_sum / action_count
        action_var = np.maximum(
            action_sumsq / action_count - action_mean * action_mean, 0.0
        )

        self.state_mean = torch.tensor(state_mean, dtype=torch.float32)
        self.state_var = torch.tensor(state_var, dtype=torch.float32)
        self.action_mean = torch.tensor(action_mean, dtype=torch.float32)
        self.action_var = torch.tensor(action_var, dtype=torch.float32)
        return self

    def fit_from_paths(self, chunk_paths: Iterable[str | Path]) -> Normalizer:
        if not self.enabled:
            return self

        def _chunks() -> Iterable[dict[str, np.ndarray]]:
            for path in chunk_paths:
                table = pq.read_table(Path(path), columns=["state", "action"])
                columns = table.to_pydict()
                yield {
                    "state": np.asarray(columns["state"], dtype=np.float64),
                    "action": np.asarray(columns["action"], dtype=np.float64),
                }

        return self.fit_from_chunks(_chunks())

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

    @staticmethod
    def _apply(
        tensor: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
        eps: float,
        key: str,
        *,
        inverse: bool,
    ) -> torch.Tensor:
        if tensor.shape[-1] != mean.shape[0]:
            raise ValueError(
                f"{key} last dimension {tensor.shape[-1]} does not match "
                f"normalizer dimension {mean.shape[0]}"
            )
        mean = mean.to(dtype=tensor.dtype, device=tensor.device)
        std = torch.sqrt(var.to(dtype=tensor.dtype, device=tensor.device) + eps)
        if inverse:
            return tensor * std + mean
        return (tensor - mean) / std

    def transform(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return dict(batch)
        self._require_fitted()

        result = dict(batch)
        for key in STATE_KEYS:
            if key in result:
                result[key] = self._apply(
                    result[key],
                    self.state_mean,
                    self.state_var,
                    self.eps,
                    key,
                    inverse=False,
                )
        for key in ACTION_KEYS:
            if key in result:
                result[key] = self._apply(
                    result[key],
                    self.action_mean,
                    self.action_var,
                    self.eps,
                    key,
                    inverse=False,
                )
        return result

    def inverse_transform(
        self, batch: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return dict(batch)
        self._require_fitted()

        result = dict(batch)
        for key in STATE_KEYS:
            if key in result:
                result[key] = self._apply(
                    result[key],
                    self.state_mean,
                    self.state_var,
                    self.eps,
                    key,
                    inverse=True,
                )
        for key in ACTION_KEYS:
            if key in result:
                result[key] = self._apply(
                    result[key],
                    self.action_mean,
                    self.action_var,
                    self.eps,
                    key,
                    inverse=True,
                )
        return result

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"enabled": self.enabled, "eps": self.eps}
        if self.is_fitted:
            data["state"] = {
                "mean": self.state_mean.tolist(),
                "var": self.state_var.tolist(),
            }
            data["action"] = {
                "mean": self.action_mean.tolist(),
                "var": self.action_var.tolist(),
            }
        elif self.enabled:
            raise RuntimeError("Cannot serialize an unfitted normalizer")
        return data

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Normalizer:
        normalizer = cls(
            enabled=bool(data.get("enabled", True)),
            eps=float(data.get("eps", 1e-6)),
        )
        if "state" in data and "action" in data:
            normalizer.state_mean = torch.tensor(
                data["state"]["mean"], dtype=torch.float32
            )
            normalizer.state_var = torch.tensor(
                data["state"]["var"], dtype=torch.float32
            )
            normalizer.action_mean = torch.tensor(
                data["action"]["mean"], dtype=torch.float32
            )
            normalizer.action_var = torch.tensor(
                data["action"]["var"], dtype=torch.float32
            )
        return normalizer

    @classmethod
    def load(cls, path: str | Path) -> Normalizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["Normalizer"]
