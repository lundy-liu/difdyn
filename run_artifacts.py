"""Unified artifact layout for DifDyn training runs."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from evaluator.report import (
    ReportMetadata,
    describe_config,
    describe_weights,
    generate_report,
    sha256_file,
)
from export.model_exporter import export_model

REPORT_ID_PATTERN = re.compile(r"Report ID: `([^`]+)`")


@dataclass
class RunArtifacts:
    """Owns all files produced by one run under a shared ``runs/`` root."""

    root: str | Path = "runs"
    run_id: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.created_at = self.created_at or datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self.run_id = self.run_id or self._default_run_id()
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _default_run_id(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"{stamp}-{uuid.uuid4().hex[:6]}"

    @property
    def run_dir(self) -> Path:
        return self.root / self.run_id

    @property
    def history_path(self) -> Path:
        return self.run_dir / "history.json"

    @property
    def predictions_path(self) -> Path:
        return self.run_dir / "predictions.json"

    @property
    def report_path(self) -> Path:
        return self.run_dir / "report.md"

    @property
    def curves_dir(self) -> Path:
        return self.run_dir / "curves"

    @property
    def export_dir(self) -> Path:
        return self.run_dir / "export"

    @property
    def weights_path(self) -> Path:
        return self.export_dir / "model.safetensors"

    @property
    def model_config_path(self) -> Path:
        return self.export_dir / "model_config.json"

    @property
    def index_path(self) -> Path:
        return self.run_dir / "run.json"

    def save_logs(self, trainer: Any) -> dict[str, Path]:
        """Persist trainer history and prediction samples at dashboard paths."""
        trainer.save_history(self.history_path)
        predictions = getattr(trainer, "prediction_sample", None)
        if predictions is None:
            predictions = {"target": [], "pred": []}
        self.predictions_path.write_text(
            json.dumps(predictions, indent=2), encoding="utf-8"
        )
        return {"history": self.history_path, "predictions": self.predictions_path}

    def write_report(
        self,
        metrics: Mapping[str, float],
        metadata: ReportMetadata,
        *,
        curves: Mapping[str, Any] | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
    ) -> Path:
        return generate_report(
            self.run_dir,
            metrics,
            metadata,
            curves=curves,
            config_snapshot=config_snapshot,
        )

    def report_id(self) -> str | None:
        if not self.report_path.is_file():
            return None
        match = REPORT_ID_PATTERN.search(self.report_path.read_text(encoding="utf-8"))
        return match.group(1) if match else None

    def write_index(
        self,
        config: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write a run-level index binding logs, report, config, and weights."""
        weight_version = (
            describe_weights(self.weights_path)
            if self.weights_path.is_file()
            else "pending"
        )
        payload = {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "scene": config.sim.scene,
            "model_backend": config.model.backend,
            "config_version": describe_config(config),
            "weight_version": weight_version,
            "weights_sha256": (
                sha256_file(self.weights_path)
                if self.weights_path.is_file()
                else None
            ),
            "report_id": self.report_id(),
            "paths": {
                "history": self.history_path.name,
                "predictions": self.predictions_path.name,
                "report": self.report_path.name,
                "curves": self.curves_dir.name,
                "weights": str(self.weights_path.relative_to(self.run_dir)),
                "model_config": str(
                    self.model_config_path.relative_to(self.run_dir)
                ),
            },
            "metadata": dict(metadata or {}),
        }
        self.index_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        return self.index_path

    def finalize(
        self,
        *,
        trainer: Any,
        model: Any,
        config: Any,
        metrics: Mapping[str, float],
        normalizer: Any | None = None,
        curves: Mapping[str, Any] | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        report_metadata: ReportMetadata | None = None,
    ) -> dict[str, Path]:
        """Save logs, export weights, write a bound report, and index the run."""
        paths = self.save_logs(trainer)

        export_model(
            self.export_dir,
            model,
            config,
            normalizer=normalizer,
            generated_at=self.created_at,
        )
        weight_version = describe_weights(self.weights_path)

        extra_metadata = dict(metadata or {})
        binding = report_metadata or ReportMetadata(
            scene=config.sim.scene,
            config_version="",
            weight_version=weight_version,
        )
        binding = replace(
            binding,
            config_version=binding.config_version or describe_config(config),
            weight_version=weight_version,
            model_backend=binding.model_backend or config.model.backend,
            generated_at=binding.generated_at or self.created_at,
        )
        report_path = self.write_report(
            metrics,
            binding,
            curves=curves,
            config_snapshot=(
                config_snapshot if config_snapshot is not None else asdict(config)
            ),
        )
        export_model(
            self.export_dir,
            model,
            config,
            normalizer=normalizer,
            metadata={
                "run_id": self.run_id,
                "report_id": self.report_id(),
                **binding.__dict__,
                **extra_metadata,
            },
            generated_at=self.created_at,
        )

        paths.update(
            {
                "report": report_path,
                "weights": self.weights_path,
                "model_config": self.model_config_path,
                "index": self.write_index(config, metadata=extra_metadata),
            }
        )
        return paths


__all__ = ["RunArtifacts"]
