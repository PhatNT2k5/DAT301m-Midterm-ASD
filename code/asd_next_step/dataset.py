"""Dataset selection helpers shared by next-step commands.

This module deliberately reuses the Midterm indexer because it has no
TensorFlow dependency. It only adds stable, repository-relative clip IDs and
strict selection rules for the three DCASE splits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from asd_baseline.dataset_index import build_index

from .config import DATASET_NAMES, DATASETS_ROOT, DEVELOPMENT_MACHINES, EVALUATION_MACHINES


def indexed_dataset(root: Path = DATASETS_ROOT) -> pd.DataFrame:
    index = build_index(root).copy()
    root_resolved = root.resolve()

    def clip_id(value: str) -> str:
        path = Path(value).resolve()
        try:
            return path.relative_to(root_resolved).as_posix()
        except ValueError:
            return path.as_posix()

    index["clip_id"] = index["file_path"].map(clip_id)
    index["file_name"] = index["file_path"].map(lambda value: Path(value).name)
    return index


def machines_for_dataset(dataset: str) -> tuple[str, ...]:
    if dataset == "development":
        return DEVELOPMENT_MACHINES
    if dataset in {"additional", "evaluation"}:
        return EVALUATION_MACHINES
    raise ValueError(f"Unknown dataset key: {dataset}")


def select_records(
    index: pd.DataFrame,
    dataset: str,
    machine: str,
    split: str,
) -> pd.DataFrame:
    if dataset not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset key: {dataset}")
    expected_machines = machines_for_dataset(dataset)
    if machine not in expected_machines:
        raise ValueError(f"Machine {machine!r} is not part of {dataset}")

    selected = index[
        (index["dataset"] == DATASET_NAMES[dataset])
        & (index["machine_type"] == machine)
        & (index["split"] == split)
    ].copy()
    if split == "train":
        selected = selected[selected["label"] == "normal"]
    elif dataset == "development" and split == "test":
        selected = selected[selected["label"].isin(["normal", "anomaly"])]
    elif dataset == "evaluation" and split == "test":
        selected = selected[selected["label"] == "unknown"]

    return selected.sort_values("file_path").reset_index(drop=True)


def sample_train_records(records: pd.DataFrame, maximum: int | None, seed: int = 42) -> pd.DataFrame:
    """Sample normal train clips while retaining scarce target clips first."""

    records = records.sort_values("file_path").reset_index(drop=True)
    if maximum is None or len(records) <= maximum:
        return records
    if maximum <= 0:
        raise ValueError("maximum must be positive")

    rng = np.random.default_rng(seed)
    target = records[records["domain"] == "target"]
    source = records[records["domain"] == "source"]
    other = records[~records["domain"].isin(["source", "target"])]
    pieces: list[pd.DataFrame] = []
    remaining = maximum
    for block in (target, other, source):
        if remaining <= 0 or block.empty:
            continue
        if len(block) <= remaining:
            pieces.append(block)
            remaining -= len(block)
        else:
            choices = np.sort(rng.choice(len(block), size=remaining, replace=False))
            pieces.append(block.iloc[choices])
            remaining = 0
    return pd.concat(pieces, ignore_index=True).sort_values("file_path").reset_index(drop=True)


def sample_test_records(records: pd.DataFrame, maximum: int | None, seed: int = 42) -> pd.DataFrame:
    """Deterministic balanced sampling for smoke tests only."""

    records = records.sort_values("file_path").reset_index(drop=True)
    if maximum is None or len(records) <= maximum:
        return records
    if maximum <= 0:
        raise ValueError("maximum must be positive")

    rng = np.random.default_rng(seed)
    grouping = [column for column in ("label", "domain") if column in records.columns]
    groups = list(records.groupby(grouping, dropna=False, sort=True))
    if not groups:
        choices = np.sort(rng.choice(len(records), size=maximum, replace=False))
        return records.iloc[choices].reset_index(drop=True)

    allocations = [maximum // len(groups)] * len(groups)
    for idx in range(maximum % len(groups)):
        allocations[idx] += 1

    pieces: list[pd.DataFrame] = []
    used: set[int] = set()
    for allocation, (_, group) in zip(allocations, groups):
        count = min(allocation, len(group))
        if count:
            chosen_positions = rng.choice(len(group), size=count, replace=False)
            chosen = group.iloc[np.sort(chosen_positions)]
            pieces.append(chosen)
            used.update(int(index) for index in chosen.index)

    selected = pd.concat(pieces) if pieces else records.iloc[0:0]
    if len(selected) < maximum:
        remaining = records.loc[~records.index.isin(used)]
        extra_count = min(maximum - len(selected), len(remaining))
        chosen_positions = rng.choice(len(remaining), size=extra_count, replace=False)
        selected = pd.concat([selected, remaining.iloc[np.sort(chosen_positions)]])

    return selected.sort_values("file_path").reset_index(drop=True)


def machine_train_test(
    index: pd.DataFrame,
    dataset: str,
    machine: str,
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_dataset = "development" if dataset == "development" else "additional"
    train = select_records(index, train_dataset, machine, "train")
    test = select_records(index, dataset, machine, "test")
    if train.empty:
        raise ValueError(f"No normal training files found for {machine} in {train_dataset}")
    if test.empty:
        raise ValueError(f"No test files found for {machine} in {dataset}")
    return (
        sample_train_records(train, max_train, seed),
        sample_test_records(test, max_test, seed),
    )
