"""Internal prediction tables and official DCASE CSV writers."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


INTERNAL_PREDICTION_COLUMNS = (
    "file_name",
    "file_path",
    "machine_type",
    "section",
    "known_domain_if_training_or_development",
    "label_if_available",
    "knn_raw_source",
    "knn_raw_target",
    "knn_cal_source",
    "knn_cal_target",
    "knn_domain_score",
    "knn_rank_score",
    "maha_raw_source",
    "maha_raw_target",
    "maha_cal_source",
    "maha_cal_target",
    "maha_domain_score",
    "maha_rank_score",
    "local_score",
    "global_score",
    "final_anomaly_score",
    "decision",
    "config_id",
)

SCORE_COLUMNS = (
    "knn_raw_source",
    "knn_raw_target",
    "knn_cal_source",
    "knn_cal_target",
    "knn_domain_score",
    "knn_rank_score",
    "maha_raw_source",
    "maha_raw_target",
    "maha_cal_source",
    "maha_cal_target",
    "maha_domain_score",
    "maha_rank_score",
    "local_score",
    "global_score",
    "final_anomaly_score",
)


def validate_internal_predictions(predictions: pd.DataFrame) -> None:
    missing = [column for column in INTERNAL_PREDICTION_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")
    if predictions.empty:
        raise ValueError("Prediction table is empty")
    identity_columns = ["machine_type", "section", "file_name"]
    duplicate_mask = predictions.duplicated(subset=identity_columns)
    if duplicate_mask.any():
        duplicates = predictions.loc[duplicate_mask, identity_columns].to_dict(orient="records")
        raise ValueError(f"Duplicate clip identities in prediction table: {duplicates[:5]}")
    for column in SCORE_COLUMNS:
        values = predictions[column].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values in prediction column {column}")
    decisions = predictions["decision"].to_numpy()
    if not np.all(np.isin(decisions, [0, 1])):
        raise ValueError("decision must contain only 0 or 1")


def write_internal_predictions(predictions: pd.DataFrame, path: Path) -> Path:
    validate_internal_predictions(predictions)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    predictions.loc[:, INTERNAL_PREDICTION_COLUMNS].to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def threshold_from_oof(oof_final_scores: np.ndarray, quantile: float = 0.99) -> float:
    reference = np.asarray(oof_final_scores, dtype=np.float64)
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("OOF threshold reference must be a non-empty vector")
    if not np.all(np.isfinite(reference)):
        raise ValueError("OOF threshold reference must be finite")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    return float(np.quantile(reference, quantile))


def apply_decision(scores: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(values)) or not np.isfinite(threshold):
        raise ValueError("Scores and threshold must be finite")
    return (values >= threshold).astype(np.int32)


def _write_two_column_csv(path: Path, rows: Iterable[tuple[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)
    temporary.replace(path)


def write_official_files(
    predictions: pd.DataFrame,
    output_dir: Path,
    expected_files_per_machine: int | None = 200,
) -> list[Path]:
    """Write the headerless two-column format consumed by the official evaluator."""

    validate_internal_predictions(predictions)
    written: list[Path] = []
    group_columns = ["machine_type", "section"]
    for (machine, section), group in predictions.groupby(group_columns, sort=True):
        group = group.sort_values("file_name").reset_index(drop=True)
        if expected_files_per_machine is not None and len(group) != expected_files_per_machine:
            raise ValueError(
                f"Expected {expected_files_per_machine} test files for {machine} section {section}, "
                f"found {len(group)}"
            )
        if group["file_name"].duplicated().any():
            raise ValueError(f"Duplicate filenames for {machine} section {section}")

        section_text = str(section)
        if section_text.isdigit():
            section_text = section_text.zfill(2)
        score_path = output_dir / f"anomaly_score_{machine}_section_{section_text}_test.csv"
        decision_path = output_dir / f"decision_result_{machine}_section_{section_text}_test.csv"
        score_rows = zip(group["file_name"], group["final_anomaly_score"].astype(float))
        decision_rows = zip(group["file_name"], group["decision"].astype(int))
        _write_two_column_csv(score_path, score_rows)
        _write_two_column_csv(decision_path, decision_rows)
        written.extend([score_path, decision_path])
    return written


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def freeze_prediction_manifest(paths: Iterable[Path], manifest_path: Path) -> dict[str, object]:
    resolved = sorted((Path(path) for path in paths), key=lambda value: value.name)
    payload: dict[str, object] = {
        "status": "frozen",
        "files": [
            {
                "name": path.name,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in resolved
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(manifest_path)
    return payload
