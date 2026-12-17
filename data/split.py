"""Trajectory-level train/validation split for chunked datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from .storage import CHUNK_PATTERN


@dataclass(frozen=True)
class DatasetSplit:
    train_chunks: list[Path]
    val_chunks: list[Path]
    train_trajectories: list[int]
    val_trajectories: list[int]


def list_chunk_paths(dataset_dir: str | Path) -> list[Path]:
    directory = Path(dataset_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    indexed: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = CHUNK_PATTERN.match(path.name)
        if match:
            indexed.append((int(match.group(1)), path))

    if not indexed:
        raise FileNotFoundError(f"No trajectory chunks found in {directory}")

    indexed.sort(key=lambda item: item[0])
    return [path for _, path in indexed]


def _read_timesteps(path: Path) -> list[int]:
    table = pq.read_table(path, columns=["timestep"])
    timesteps = [int(value) for value in table.column("timestep").to_pylist()]
    if not timesteps:
        raise ValueError(f"Chunk is empty: {path}")
    for previous, current in zip(timesteps, timesteps[1:]):
        if current != previous + 1:
            raise ValueError(
                f"Chunk {path.name} contains non-contiguous timesteps; "
                "each chunk must belong to a single trajectory"
            )
    return timesteps


def group_chunks_by_trajectory(chunk_paths: list[Path]) -> list[list[Path]]:
    """Group consecutive chunk files that belong to the same trajectory."""
    groups: list[list[Path]] = []
    previous_last: int | None = None

    for path in chunk_paths:
        timesteps = _read_timesteps(path)
        first, last = timesteps[0], timesteps[-1]
        if groups and previous_last is not None and first == previous_last + 1:
            groups[-1].append(path)
        else:
            groups.append([path])
        previous_last = last

    return groups


def split_dataset(
    dataset_dir: str | Path,
    train_ratio: float,
    *,
    seed: int | None = None,
) -> DatasetSplit:
    """Split chunks into train/val sets without splitting a trajectory."""
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio!r}")

    chunk_paths = list_chunk_paths(dataset_dir)
    groups = group_chunks_by_trajectory(chunk_paths)
    if len(groups) < 2:
        raise ValueError(
            "At least 2 trajectories are required for a train/val split, "
            f"found {len(groups)}"
        )

    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)

    n_train = max(1, min(len(groups) - 1, int(round(len(groups) * train_ratio))))
    train_ids = order[:n_train]
    val_ids = order[n_train:]

    train_chunks = [path for index in train_ids for path in groups[index]]
    val_chunks = [path for index in val_ids for path in groups[index]]

    return DatasetSplit(
        train_chunks=train_chunks,
        val_chunks=val_chunks,
        train_trajectories=train_ids,
        val_trajectories=val_ids,
    )


__all__ = [
    "DatasetSplit",
    "list_chunk_paths",
    "group_chunks_by_trajectory",
    "split_dataset",
]
