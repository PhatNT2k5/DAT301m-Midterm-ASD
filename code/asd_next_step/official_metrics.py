from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


COMPONENT_COLUMNS = ("source_auc", "target_auc", "pauc")


def harmonic_mean(values: Any) -> float:
    """Harmonic mean that preserves an exact zero official component."""

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("At least one metric component is required")
    if not np.all(np.isfinite(array)):
        raise ValueError("Metric components must be finite")
    if np.any(array < 0.0):
        raise ValueError("Metric components cannot be negative")
    if np.any(array == 0.0):
        return 0.0
    return float(array.size / np.sum(1.0 / array))


def _label_masks(labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    normal = np.zeros(len(labels), dtype=bool)
    anomaly = np.zeros(len(labels), dtype=bool)
    for index, value in enumerate(labels.to_numpy()):
        if isinstance(value, (bool, int, np.integer)):
            encoded = int(value)
            if encoded == 0:
                normal[index] = True
            elif encoded == 1:
                anomaly[index] = True
            else:
                raise ValueError(f"Unsupported numeric label: {value!r}")
            continue
        text = str(value).strip().lower()
        if text in {"normal", "0", "false"}:
            normal[index] = True
        elif text in {"anomaly", "anomalous", "1", "true"}:
            anomaly[index] = True
        else:
            raise ValueError(f"Unsupported label: {value!r}")
    return normal, anomaly


def _auc(negative_scores: np.ndarray, positive_scores: np.ndarray, *, max_fpr: float | None = None) -> float:
    if negative_scores.size == 0 or positive_scores.size == 0:
        raise ValueError("Each official AUC component requires normal negatives and anomaly positives")
    labels = np.concatenate(
        [np.zeros(negative_scores.size, dtype=np.int8), np.ones(positive_scores.size, dtype=np.int8)]
    )
    scores = np.concatenate([negative_scores, positive_scores])
    return float(roc_auc_score(labels, scores, max_fpr=max_fpr))


def compute_section_components(
    predictions: pd.DataFrame,
    *,
    score_col: str = "score",
    machine_col: str = "machine_type",
    section_col: str = "section",
    domain_col: str = "domain",
    label_col: str = "label",
) -> pd.DataFrame:
    """Compute official source AUC, target AUC, and pAUC per section.

    Both domain AUCs use every anomaly in the section as the positive set. Their
    negative sets differ: source-normal clips for source AUC and target-normal
    clips for target AUC. pAUC uses all normal and all anomaly clips.
    """

    required = {score_col, machine_col, section_col, domain_col, label_col}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")
    if predictions.empty:
        raise ValueError("predictions must be non-empty")

    rows: list[dict[str, Any]] = []
    for (machine_type, section), group in predictions.groupby(
        [machine_col, section_col], sort=True, dropna=False
    ):
        scores = group[score_col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(scores)):
            raise ValueError(f"Non-finite scores for {machine_type}/{section}")
        normal_mask, anomaly_mask = _label_masks(group[label_col])
        domains = group[domain_col].astype(str).str.strip().str.lower().to_numpy()
        unknown_domains = sorted(set(domains[normal_mask]).difference({"source", "target"}))
        if unknown_domains:
            raise ValueError(f"Unknown normal domains for {machine_type}/{section}: {unknown_domains}")

        anomaly_scores = scores[anomaly_mask]
        source_normal_scores = scores[normal_mask & (domains == "source")]
        target_normal_scores = scores[normal_mask & (domains == "target")]
        all_normal_scores = scores[normal_mask]
        rows.append(
            {
                "machine_type": machine_type,
                "section": section,
                "source_auc": _auc(source_normal_scores, anomaly_scores),
                "target_auc": _auc(target_normal_scores, anomaly_scores),
                "pauc": _auc(all_normal_scores, anomaly_scores, max_fpr=0.1),
                "n_source_normal": int(source_normal_scores.size),
                "n_target_normal": int(target_normal_scores.size),
                "n_anomaly": int(anomaly_scores.size),
            }
        )
    return pd.DataFrame(rows)


def official_omega_from_components(
    components: pd.DataFrame,
    *,
    expected_sections: int | None = None,
) -> float:
    missing = sorted(set(COMPONENT_COLUMNS).difference(components.columns))
    if missing:
        raise ValueError(f"Missing official component columns: {missing}")
    if components.empty:
        raise ValueError("components must be non-empty")
    if expected_sections is not None and len(components) != int(expected_sections):
        raise ValueError(
            f"Expected {int(expected_sections)} sections, got {len(components)}"
        )
    values = components.loc[:, COMPONENT_COLUMNS].to_numpy(dtype=np.float64).reshape(-1)
    return harmonic_mean(values)


@dataclass(frozen=True)
class OfficialMetricsResult:
    components: pd.DataFrame
    omega: float

    @property
    def component_values(self) -> np.ndarray:
        return self.components.loc[:, COMPONENT_COLUMNS].to_numpy(dtype=np.float64).reshape(-1)


def compute_official_metrics(
    predictions: pd.DataFrame,
    *,
    score_col: str = "score",
    machine_col: str = "machine_type",
    section_col: str = "section",
    domain_col: str = "domain",
    label_col: str = "label",
    expected_sections: int | None = None,
) -> OfficialMetricsResult:
    components = compute_section_components(
        predictions,
        score_col=score_col,
        machine_col=machine_col,
        section_col=section_col,
        domain_col=domain_col,
        label_col=label_col,
    )
    omega = official_omega_from_components(components, expected_sections=expected_sections)
    return OfficialMetricsResult(components=components, omega=omega)

