"""Training loop for DifDyn dynamics models."""

from __future__ import annotations

import json
import resource
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.checkpoint import checkpoint

from runtime import (
    OutOfMemoryGuidanceError,
    UnstableGradientError,
    gradient_guidance,
    is_oom_error,
    oom_guidance,
)

if TYPE_CHECKING:
    from config.config_loader import Config
    from data.normalizer import Normalizer
    from data.streaming_loader import StreamingLoader
    from models.base import BaseDynModel

    from .losses import CombinedLoss


def _resource_usage() -> dict[str, float]:
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    usage = {"max_rss_mib": max_rss / divisor}
    if torch.cuda.is_available():
        usage["cuda_allocated_mib"] = torch.cuda.memory_allocated() / (1024 * 1024)
    return usage


class Trainer:
    """Runs epoch-based training over streamed trajectory batches."""

    def __init__(
        self,
        config: Config,
        model: BaseDynModel,
        loss_fn: CombinedLoss,
        loader: StreamingLoader,
        *,
        normalizer: Normalizer | None = None,
    ) -> None:
        if config.trainer.distributed:
            raise NotImplementedError(
                "Distributed training is reserved and not implemented; "
                "missing module: trainer.distributed"
            )
        if config.trainer.joint_rl:
            raise NotImplementedError(
                "Joint RL optimization is reserved and not implemented; "
                "missing module: trainer.joint_rl"
            )
        if config.trainer.optimizer != "adamw":
            raise ValueError(
                f"Unsupported optimizer {config.trainer.optimizer!r}; expected 'adamw'"
            )

        self.config = config
        self.model = model
        self.loss_fn = loss_fn
        self.loader = loader
        self.normalizer = normalizer
        self.grad_clip = float(config.trainer.grad_clip)
        self.gradient_checkpointing = bool(config.trainer.gradient_checkpointing)
        self.history: list[dict[str, float]] = []
        self.prediction_sample: dict[str, list[float]] | None = None

        if normalizer is not None:
            self.loss_fn.context["normalizer"] = normalizer

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=float(config.trainer.lr)
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, int(config.trainer.epochs))
        )

    def _forward(self, state: torch.Tensor, action: torch.Tensor):
        if self.gradient_checkpointing:
            return checkpoint(self.model, state, action, use_reentrant=False)
        return self.model(state, action)

    def train(self, num_epochs: int | None = None) -> list[dict[str, float]]:
        epochs = self.config.trainer.epochs if num_epochs is None else int(num_epochs)
        if epochs < 1:
            raise ValueError(f"num_epochs must be >= 1, got {epochs}")

        try:
            return self._train_epochs(epochs)
        except Exception as exc:
            if is_oom_error(exc):
                raise OutOfMemoryGuidanceError(oom_guidance(self.config)) from exc
            raise

    def _gradients_are_finite(self) -> bool:
        return all(
            bool(torch.isfinite(param.grad).all())
            for param in self.model.parameters()
            if param.grad is not None
        )

    def _train_epochs(self, epochs: int) -> list[dict[str, float]]:
        for epoch in range(1, epochs + 1):
            self.model.train()
            totals: dict[str, float] = defaultdict(float)
            batches = 0

            for batch in self.loader:
                if self.normalizer is not None:
                    batch = self.normalizer.transform(batch)

                pred, uncertainty = self._forward(batch["state"], batch["action"])
                total, parts = self.loss_fn(batch, pred, uncertainty)

                if self.prediction_sample is None or (epoch == epochs and batches == 0):
                    with torch.no_grad():
                        self.prediction_sample = {
                            "target": batch["next_state"][:64].detach().cpu().tolist(),
                            "pred": pred[:64].detach().cpu().tolist(),
                        }

                self.optimizer.zero_grad(set_to_none=True)
                if not bool(torch.isfinite(total)):
                    raise UnstableGradientError(gradient_guidance(self.config))
                total.backward()
                if not self._gradients_are_finite():
                    self.optimizer.zero_grad(set_to_none=True)
                    raise UnstableGradientError(gradient_guidance(self.config))
                if self.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    if not bool(torch.isfinite(grad_norm)):
                        self.optimizer.zero_grad(set_to_none=True)
                        raise UnstableGradientError(gradient_guidance(self.config))
                self.optimizer.step()

                totals["loss"] += float(total.detach())
                for name, value in parts.items():
                    totals[name] += float(value.detach())
                batches += 1

            self.scheduler.step()
            record: dict[str, float] = {
                "epoch": epoch,
                "batches": batches,
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            for name, total_value in totals.items():
                record[name] = total_value / max(batches, 1)
            record.update(_resource_usage())
            self.history.append(record)

        return self.history

    def save_history(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target

    def save_prediction_sample(self, path: str | Path) -> Path:
        if self.prediction_sample is None:
            raise RuntimeError("Train before saving a prediction sample")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.prediction_sample, indent=2), encoding="utf-8"
        )
        return target


__all__ = ["Trainer"]
