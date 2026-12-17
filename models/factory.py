"""Model factory for DifDyn dynamics backbones."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .base import BaseDynModel
from .neural_ode import NeuralODE
from .transformer import TransformerDyn

if TYPE_CHECKING:
    from config.config_loader import Config

ModelFactory = Callable[["Config"], BaseDynModel]


def _diffusion_placeholder(config: Config) -> BaseDynModel:
    raise NotImplementedError(
        "Diffusion dynamics backbone is reserved and not implemented; "
        "missing module: models.diffusion_dyn"
    )


MODEL_REGISTRY: dict[str, ModelFactory] = {
    "neural_ode": NeuralODE,
    "transformer": TransformerDyn,
    "diffusion": _diffusion_placeholder,
}


def register_model(name: str, factory: ModelFactory | None = None):
    """Register a model factory, directly or as a decorator."""
    if factory is None:
        def decorator(model_factory: ModelFactory) -> ModelFactory:
            MODEL_REGISTRY[name] = model_factory
            return model_factory

        return decorator

    MODEL_REGISTRY[name] = factory
    return factory


def build_model(config: Config) -> BaseDynModel:
    backend = config.model.backend
    if backend not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(
            f"Unknown model backend {backend!r}; expected one of: {available}"
        )
    return MODEL_REGISTRY[backend](config)


__all__ = ["MODEL_REGISTRY", "build_model", "register_model"]
