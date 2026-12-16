"""Parquet storage for synthetic trajectory chunks."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

if TYPE_CHECKING:
    from config.config_loader import Config

TRAJECTORY_FIELDS = ("timestep", "state", "action", "physics_residual")
CHUNK_PATTERN = re.compile(r"^chunk_(\d+)\.parquet$")

TRAJECTORY_SCHEMA = pa.schema(
    [
        ("timestep", pa.int64()),
        ("state", pa.list_(pa.float32())),
        ("action", pa.list_(pa.float32())),
        ("physics_residual", pa.list_(pa.float32())),
    ]
)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _vector_rows(
    value: Any, name: str, *, allow_scalar_rows: bool = False
) -> list[list[float]]:
    array = _to_numpy(value)
    if array.ndim == 2:
        return array.astype(np.float32, copy=False).tolist()
    if array.ndim == 1 and allow_scalar_rows:
        return [[float(item)] for item in array.astype(np.float32, copy=False).tolist()]
    raise ValueError(f"{name} must be 2-D for chunk storage, got shape {array.shape}")


def _timestep_rows(value: Any) -> list[int]:
    array = _to_numpy(value)
    if array.ndim != 1:
        raise ValueError(
            f"timestep must be 1-D for chunk storage, got shape {array.shape}"
        )
    return [int(item) for item in array.tolist()]


class TrajectoryWriter:
    """Writes trajectory chunks as parquet files with resumable numbering.

    Files are named ``chunk_000000.parquet``, ``chunk_000001.parquet``, and so
    on inside ``dataset_dir``. If the directory already contains chunks, the
    writer continues from the next index instead of overwriting existing files.
    """

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self._next_index = self._find_next_index()

    @classmethod
    def from_config(cls, config: Config) -> TrajectoryWriter:
        return cls(config.data.dataset_dir)

    @property
    def next_index(self) -> int:
        return self._next_index

    def _find_next_index(self) -> int:
        indices: list[int] = []
        for path in self.dataset_dir.iterdir():
            if not path.is_file():
                continue
            match = CHUNK_PATTERN.match(path.name)
            if match:
                indices.append(int(match.group(1)))
        return max(indices) + 1 if indices else 0

    def write_chunk(self, chunk: Mapping[str, Any]) -> Path:
        missing = [name for name in TRAJECTORY_FIELDS if name not in chunk]
        if missing:
            raise KeyError(
                f"Chunk is missing required fields: {', '.join(missing)}"
            )

        timesteps = _timestep_rows(chunk["timestep"])
        state = _vector_rows(chunk["state"], "state")
        action = _vector_rows(chunk["action"], "action")
        residual = _vector_rows(
            chunk["physics_residual"], "physics_residual", allow_scalar_rows=True
        )

        lengths = {len(timesteps), len(state), len(action), len(residual)}
        if len(lengths) != 1:
            raise ValueError(
                f"Chunk fields must have equal length, got {sorted(lengths)}"
            )
        if not timesteps:
            raise ValueError("Chunk must contain at least one timestep")

        table = pa.table(
            {
                "timestep": pa.array(timesteps, type=pa.int64()),
                "state": pa.array(state, type=pa.list_(pa.float32())),
                "action": pa.array(action, type=pa.list_(pa.float32())),
                "physics_residual": pa.array(residual, type=pa.list_(pa.float32())),
            },
            schema=TRAJECTORY_SCHEMA,
        )

        path = self.dataset_dir / f"chunk_{self._next_index:06d}.parquet"
        tmp_path = self.dataset_dir / f".{path.name}.tmp"
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, path)
        self._next_index += 1
        return path


__all__ = ["TrajectoryWriter", "TRAJECTORY_FIELDS", "TRAJECTORY_SCHEMA"]
