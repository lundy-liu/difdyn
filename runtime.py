"""Reliability errors and actionable configuration guidance."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.config_loader import Config


class DifDynRuntimeError(RuntimeError):
    """Base class for recoverable runtime failures with config guidance."""


class OutOfMemoryGuidanceError(DifDynRuntimeError):
    """Raised when an OOM is caught and translated into config advice."""


class UnstableGradientError(DifDynRuntimeError):
    """Raised when gradients are non-finite or contact gradients look unstable."""


def is_oom_error(error: BaseException) -> bool:
    """Recognize CPU/CUDA/MPS out-of-memory failures without importing torch."""
    if isinstance(error, MemoryError):
        return True
    if type(error).__name__ == "OutOfMemoryError":
        return True
    message = str(error).lower()
    return (
        "out of memory" in message
        or "cuda oom" in message
        or "allocator is out of memory" in message
    )


def oom_guidance(config: Config) -> str:
    """Build actionable OOM advice from the current configuration."""
    return (
        "Out of memory. Try: lower trainer.batch_size "
        f"(current {config.trainer.batch_size}); "
        "set trainer.gradient_checkpointing=true "
        f"(current {str(config.trainer.gradient_checkpointing).lower()}); "
        "keep parallel paths off (sim.vectorized=false, "
        "trainer.distributed=false, data.num_workers=0); "
        "reduce rollout.write_chunk_size "
        f"(current {config.rollout.write_chunk_size}); "
        "keep data.keep_in_memory=false."
    )


def gradient_guidance(config: Config) -> str:
    """Build advice for unstable differentiable-contact gradients."""
    return (
        "Unstable or non-finite gradients detected. Try: lower "
        "loss.physics_residual_weight "
        f"(current {config.loss.physics_residual_weight}), or enable/tighten "
        "gradient clipping with trainer.grad_clip > 0 "
        f"(current {config.trainer.grad_clip}); "
        "also verify the environment differentiable_step implementation."
    )


__all__ = [
    "DifDynRuntimeError",
    "OutOfMemoryGuidanceError",
    "UnstableGradientError",
    "gradient_guidance",
    "is_oom_error",
    "oom_guidance",
]
