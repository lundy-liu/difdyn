"""Markdown evaluation reports with error curves for DifDyn."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METRIC_LABELS: dict[str, str] = {
    "single_step_mse": "Single-step MSE",
    "open_loop_rollout_error": "Open-loop rollout error",
    "contact_event_error": "Contact event error",
    "uncertainty_calibration": "Uncertainty calibration",
}


@dataclass(frozen=True)
class ReportMetadata:
    scene: str
    config_version: str
    weight_version: str
    model_backend: str = ""
    generated_at: str = ""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_config(config: Any) -> str:
    if isinstance(config, str):
        return config
    payload = json.dumps(asdict(config), sort_keys=True, default=str)
    return f"sha256:{sha256_text(payload)[:12]}"


def describe_weights(value: str | Path) -> str:
    path = Path(value)
    if path.is_file():
        return f"sha256:{sha256_file(path)[:12]}"
    return str(value)


def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "curve"


def _svg_chart(values: Sequence[float], title: str) -> str:
    width, height, padding = 640, 240, 48
    if not values:
        points = ""
        low = high = 0.0
    else:
        low, high = min(values), max(values)
        span = high - low or 1.0
        step = (width - 2 * padding) / max(len(values) - 1, 1)
        coordinates = [
            (
                padding + index * step,
                height - padding - (value - low) / span * (height - 2 * padding),
            )
            for index, value in enumerate(values)
        ]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)

    escaped_title = html.escape(title)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{padding}" y="28" font-size="16" font-family="sans-serif">{escaped_title}</text>
  <line x1="{padding}" y1="{height - padding}" x2="{width - padding}" y2="{height - padding}" stroke="#888"/>
  <line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height - padding}" stroke="#888"/>
  <text x="4" y="{padding + 4}" font-size="12" font-family="sans-serif">{high:.4g}</text>
  <text x="4" y="{height - padding}" font-size="12" font-family="sans-serif">{low:.4g}</text>
  <polyline fill="none" stroke="#2b6cb0" stroke-width="2" points="{points}"/>
</svg>
"""


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def generate_report(
    output_dir: str | Path,
    metrics: Mapping[str, float],
    metadata: ReportMetadata,
    *,
    curves: Mapping[str, Sequence[float]] | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
) -> Path:
    """Write a reproducible Markdown report and return its path."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    curves_dir = directory / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    generated_at = metadata.generated_at or datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    metadata = ReportMetadata(
        scene=metadata.scene,
        config_version=metadata.config_version,
        weight_version=metadata.weight_version,
        model_backend=metadata.model_backend,
        generated_at=generated_at,
    )

    binding = asdict(metadata)
    report_id_payload = json.dumps(
        {"binding": binding, "metrics": dict(metrics), "curves": list(curves or {})},
        sort_keys=True,
        default=str,
    )
    report_id = sha256_text(report_id_payload)[:12]

    lines = [
        "# DifDyn Evaluation Report",
        "",
        f"- Report ID: `{report_id}`",
        f"- Generated at: {generated_at}",
        "",
        "## Binding",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    for key, value in binding.items():
        lines.append(f"| {key} | `{_markdown_cell(value)}` |")

    lines.extend(["", "## Metrics", "", "| Metric | Value |", "| --- | --- |"])
    for name, value in metrics.items():
        label = METRIC_LABELS.get(name, name)
        lines.append(f"| {label} | {float(value):.6f} |")

    lines.extend(["", "## Error curves", ""])
    if curves:
        for name, values in curves.items():
            filename = f"{_safe_name(name)}.svg"
            (curves_dir / filename).write_text(
                _svg_chart(list(values), name), encoding="utf-8"
            )
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"![{name}](curves/{filename})")
            lines.append("")
    else:
        lines.append("No error curves were provided.")
        lines.append("")

    if config_snapshot is not None:
        lines.extend(
            [
                "## Config snapshot",
                "",
                "```json",
                json.dumps(dict(config_snapshot), indent=2, sort_keys=True, default=str),
                "```",
                "",
            ]
        )

    report_path = directory / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


__all__ = [
    "ReportMetadata",
    "describe_config",
    "describe_weights",
    "generate_report",
    "sha256_file",
    "sha256_text",
]
