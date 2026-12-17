"""Export DifDyn dynamics models for downstream use."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors.torch import save_file
from torch import Tensor

if TYPE_CHECKING:
    from config.config_loader import Config
    from data.normalizer import Normalizer
    from models.base import BaseDynModel

WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "model_config.json"
FORMAT_VERSION = "1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report_id(path: Path) -> str | None:
    match = re.search(r"Report ID:\s*`([^`]+)`", path.read_text(encoding="utf-8"))
    return match.group(1) if match else None


def _find_report(output_dir: Path, eval_report: str | Path | None) -> Path | None:
    if eval_report is not None:
        path = Path(eval_report)
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation report does not exist: {path}")
        return path
    for candidate in (output_dir / "report.md", output_dir.parent / "report.md"):
        if candidate.is_file():
            return candidate
    return None


def _model_summary(model: BaseDynModel, config: Config) -> dict[str, Any]:
    names = (
        "state_dim",
        "action_dim",
        "hidden_dim",
        "num_layers",
        "dt",
        "use_uncertainty",
        "integration_steps",
    )
    summary = {name: getattr(model, name, None) for name in names}
    summary["backend"] = config.model.backend
    summary["class"] = type(model).__name__
    return summary


def _config_summary(config: Config) -> dict[str, Any]:
    return {
        "sim": {
            "backend": config.sim.backend,
            "scene": config.sim.scene,
            "dt": config.sim.dt,
        },
        "model": asdict(config.model),
        "trainer": asdict(config.trainer),
        "loss": asdict(config.loss),
        "export": asdict(config.export),
    }


def export_model(
    output_dir: str | Path,
    model: BaseDynModel,
    config: Config,
    *,
    normalizer: Normalizer | None = None,
    eval_report: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    generated_at: str | None = None,
) -> dict[str, Path]:
    """Export weights and a JSON manifest with traceable bindings."""
    if config.data.normalize and normalizer is None:
        raise ValueError("normalizer is required when data.normalize is enabled")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / WEIGHTS_FILENAME
    config_path = directory / CONFIG_FILENAME

    state_dict: dict[str, Tensor] = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    save_file(state_dict, str(weights_path))

    report_path = _find_report(directory, eval_report)
    evaluation = None
    if report_path is not None:
        evaluation = {
            "report_path": str(report_path),
            "report_id": _report_id(report_path),
            "sha256": _sha256_file(report_path),
        }

    if normalizer is not None:
        normalizer_data = normalizer.to_dict()
    else:
        normalizer_data = {"enabled": False}

    full_config = asdict(config)
    config_json = json.dumps(full_config, sort_keys=True, default=str)
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": _model_summary(model, config),
        "config_summary": _config_summary(config),
        "config_version": f"sha256:{_sha256_text(config_json)[:12]}",
        "normalizer": normalizer_data,
        "weights": {
            "file": WEIGHTS_FILENAME,
            "sha256": _sha256_file(weights_path),
        },
        "evaluation": evaluation,
        "metadata": dict(metadata or {}),
    }

    config_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return {"weights": weights_path, "config": config_path}


__all__ = [
    "FORMAT_VERSION",
    "CONFIG_FILENAME",
    "WEIGHTS_FILENAME",
    "export_model",
]
