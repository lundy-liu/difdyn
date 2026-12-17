"""Streaming chunked trajectory loading for DifDyn."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

if TYPE_CHECKING:
    from config.config_loader import Config

CHUNK_PATTERN = re.compile(r"^chunk_(\d+)\.parquet$")


def _list_chunk_paths(dataset_dir: Path) -> list[Path]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    indexed: list[tuple[int, Path]] = []
    for path in dataset_dir.iterdir():
        if not path.is_file():
            continue
        match = CHUNK_PATTERN.match(path.name)
        if match:
            indexed.append((int(match.group(1)), path))

    if not indexed:
        raise FileNotFoundError(f"No trajectory chunks found in {dataset_dir}")

    indexed.sort(key=lambda item: item[0])
    return [path for _, path in indexed]


def _iter_transitions(paths: list[Path]) -> Iterator[dict[str, torch.Tensor]]:
    pending: dict[str, torch.Tensor | int] | None = None

    for path in paths:
        table = pq.read_table(path)
        columns = table.to_pydict()
        timesteps = columns["timestep"]
        states = columns["state"]
        actions = columns["action"]
        residuals = columns["physics_residual"]

        for index, timestep in enumerate(timesteps):
            state = torch.tensor(states[index], dtype=torch.float32)
            action = torch.tensor(actions[index], dtype=torch.float32)
            residual = torch.tensor(residuals[index], dtype=torch.float32)

            if pending is not None and timestep == int(pending["timestep"]) + 1:
                yield {
                    "timestep": torch.tensor(pending["timestep"], dtype=torch.long),
                    "state": pending["state"],
                    "action": pending["action"],
                    "next_state": state,
                    "physics_residual": pending["residual"],
                }

            pending = {
                "timestep": int(timestep),
                "state": state,
                "action": action,
                "residual": residual,
            }


class ChunkIterableDataset(IterableDataset):
    """Iterates transitions by reading one parquet chunk at a time."""

    def __init__(self, chunk_paths: list[Path]) -> None:
        self.chunk_paths = chunk_paths

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        paths = self.chunk_paths
        if worker_info is not None:
            paths = [
                path
                for index, path in enumerate(paths)
                if index % worker_info.num_workers == worker_info.id
            ]
        yield from _iter_transitions(paths)


class StreamingLoader:
    """Batches trajectory transitions without loading the full dataset."""

    def __init__(
        self,
        config: Config,
        *,
        dataset_dir: str | Path | None = None,
        chunk_paths: list[Path] | None = None,
        batch_size: int | None = None,
    ) -> None:
        if dataset_dir is not None and chunk_paths is not None:
            raise ValueError("Specify either dataset_dir or chunk_paths, not both")

        if chunk_paths is not None:
            if not chunk_paths:
                raise ValueError("chunk_paths must not be empty")
            self.chunk_paths = list(chunk_paths)
            self.dataset_dir = self.chunk_paths[0].parent
        else:
            self.dataset_dir = (
                Path(dataset_dir)
                if dataset_dir is not None
                else Path(config.data.dataset_dir)
            )
            self.chunk_paths = _list_chunk_paths(self.dataset_dir)

        self.batch_size = (
            batch_size if batch_size is not None else config.trainer.batch_size
        )
        self.num_workers = config.data.num_workers
        self.prefetch_factor = config.data.prefetch_factor

        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"data.num_workers must be >= 0, got {self.num_workers}")
        if self.num_workers > 0 and self.prefetch_factor is None:
            raise ValueError(
                "data.prefetch_factor must be set when data.num_workers > 0"
            )
        if self.prefetch_factor is not None and self.prefetch_factor < 1:
            raise ValueError(
                f"data.prefetch_factor must be >= 1, got {self.prefetch_factor}"
            )

    def iter_batches(self) -> Iterator[dict[str, torch.Tensor]]:
        dataset = ChunkIterableDataset(self.chunk_paths)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=(
                self.prefetch_factor if self.num_workers > 0 else None
            ),
        )
        yield from dataloader

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        return self.iter_batches()


__all__ = ["StreamingLoader", "ChunkIterableDataset"]
