"""Offline inference for DifDyn models exported from training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from config.config_loader import load_config
from data.normalizer import Normalizer
from export.model_exporter import CONFIG_FILENAME, WEIGHTS_FILENAME
from models.factory import build_model

SUPPORTED_FORMAT_VERSIONS = {"1"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(export_path: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(export_path)
    if path.is_file():
        directory = path.parent
        config_path = path
    else:
        directory = path
        config_path = path / CONFIG_FILENAME

    if not config_path.is_file():
        raise FileNotFoundError(f"Model manifest does not exist: {config_path}")

    manifest = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Model manifest must be a JSON object: {config_path}")

    version = str(manifest.get("format_version", ""))
    if version not in SUPPORTED_FORMAT_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_FORMAT_VERSIONS))
        raise ValueError(
            f"Unsupported export format version {version!r}; expected: {supported}"
        )
    return directory, dict(manifest)


def _normalizer_from_manifest(manifest: Mapping[str, Any]) -> Normalizer:
    data = manifest.get("normalizer")
    if not isinstance(data, Mapping):
        raise ValueError("Model manifest is missing normalizer statistics")

    normalizer = Normalizer.from_dict(data)
    if normalizer.enabled and not normalizer.is_fitted:
        raise ValueError("Exported normalizer is enabled but missing statistics")
    return normalizer


def _config_from_manifest(
    manifest: Mapping[str, Any], normalizer: Normalizer
) -> Any:
    summary = manifest.get("config_summary")
    if not isinstance(summary, Mapping) or not isinstance(summary.get("model"), Mapping):
        raise ValueError("Model manifest is missing model configuration")

    overrides = dict(summary)
    data = dict(overrides.get("data", {}))
    data["normalize"] = normalizer.enabled
    overrides["data"] = data

    return load_config("base", overrides=overrides, environ={})


def _weights_path(directory: Path, manifest: Mapping[str, Any]) -> Path:
    info = manifest.get("weights", {})
    if not isinstance(info, Mapping):
        raise ValueError("Model manifest has an invalid weights section")

    filename = str(info.get("file", WEIGHTS_FILENAME))
    relative = Path(filename)
    if relative.is_absolute() or relative.parent != Path("."):
        raise ValueError("Manifest weights.file must be a plain filename")

    path = directory / relative
    if not path.is_file():
        raise FileNotFoundError(f"Model weights do not exist: {path}")
    return path


def _as_batch_tensor(
    value: Any, dim: int, name: str, device: torch.device
) -> tuple[Tensor, bool]:
    if isinstance(value, Tensor):
        tensor = value.detach().to(device=device, dtype=torch.float32)
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=device)

    if tensor.ndim == 1:
        if tensor.shape[-1] != dim:
            raise ValueError(
                f"{name} last dimension must be {dim}, got {tensor.shape[-1]}"
            )
        return tensor.unsqueeze(0), True

    if tensor.ndim != 2 or tensor.shape[-1] != dim:
        raise ValueError(
            f"{name} must have shape ({dim},) or (batch, {dim}), "
            f"got {tuple(tensor.shape)}"
        )
    return tensor, False


class OfflineDynamicsModel:
    """Callable wrapper around exported weights and normalizer statistics."""

    def __init__(
        self,
        model: Any,
        config: Any,
        manifest: Mapping[str, Any],
        normalizer: Normalizer,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(device or "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.config = config
        self.manifest = dict(manifest)
        self.normalizer = normalizer
        self.state_dim = int(config.model.state_dim)
        self.action_dim = int(config.model.action_dim)

    def __call__(
        self, state: Any, action: Any
    ) -> tuple[Tensor, Tensor]:
        return self.predict(state, action)

    def predict(self, state: Any, action: Any) -> tuple[Tensor, Tensor]:
        """Return raw-space ``(next_state, uncertainty)`` for state/action."""
        state_batch, state_is_single = _as_batch_tensor(
            state, self.state_dim, "state", self.device
        )
        action_batch, action_is_single = _as_batch_tensor(
            action, self.action_dim, "action", self.device
        )

        if state_batch.shape[0] != action_batch.shape[0]:
            if state_batch.shape[0] == 1:
                state_batch = state_batch.expand(action_batch.shape[0], -1)
            elif action_batch.shape[0] == 1:
                action_batch = action_batch.expand(state_batch.shape[0], -1)
            else:
                raise ValueError(
                    "state and action batch sizes must match, got "
                    f"{state_batch.shape[0]} and {action_batch.shape[0]}"
                )

        if self.normalizer.enabled:
            normalized = self.normalizer.transform(
                {"state": state_batch, "action": action_batch}
            )
            model_state = normalized["state"]
            model_action = normalized["action"]
        else:
            model_state = state_batch
            model_action = action_batch

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            predicted, uncertainty = self.model(model_state, model_action)
            if self.normalizer.enabled:
                predicted = self.normalizer.inverse_transform(
                    {"next_state": predicted}
                )["next_state"]
                state_std = torch.sqrt(
                    self.normalizer.state_var.to(
                        device=predicted.device, dtype=predicted.dtype
                    )
                    + self.normalizer.eps
                )
                uncertainty = uncertainty * state_std
        self.model.train(was_training)

        single = state_is_single and action_is_single
        if single:
            return predicted[0], uncertainty[0]
        return predicted, uncertainty

    def state_std(self) -> Tensor | None:
        """Return raw-state standard deviations used for uncertainty scaling."""
        if not self.normalizer.enabled:
            return None
        if self.normalizer.state_var is None:
            raise RuntimeError("Exported normalizer is missing state variance")
        return torch.sqrt(
            self.normalizer.state_var.to(device=self.device, dtype=torch.float32)
            + self.normalizer.eps
        )


def load_model(
    export_dir: str | Path,
    *,
    device: str | torch.device | None = None,
    verify_checksum: bool = True,
) -> OfflineDynamicsModel:
    """Load an exported model as a callable offline inference wrapper."""
    directory, manifest = _load_manifest(export_dir)
    normalizer = _normalizer_from_manifest(manifest)
    config = _config_from_manifest(manifest, normalizer)

    weights_path = _weights_path(directory, manifest)
    expected_hash = manifest.get("weights", {}).get("sha256")
    if verify_checksum and expected_hash:
        actual_hash = _sha256_file(weights_path)
        if actual_hash != str(expected_hash):
            raise ValueError(
                f"Model weight checksum mismatch: expected {expected_hash}, "
                f"got {actual_hash}"
            )

    model = build_model(config)
    state_dict = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    return OfflineDynamicsModel(
        model, config, manifest, normalizer, device=device
    )


load_offline_model = load_model


__all__ = [
    "OfflineDynamicsModel",
    "load_model",
    "load_offline_model",
    "SUPPORTED_FORMAT_VERSIONS",
]
