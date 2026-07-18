from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from asd_next_step.official_metrics import (  # noqa: E402
    compute_official_metrics,
    compute_section_components,
    harmonic_mean,
    official_omega_from_components,
)


def _one_section_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"machine_type": "fan", "section": "section_00", "domain": "source", "label": "normal", "score": 0.4},
            {"machine_type": "fan", "section": "section_00", "domain": "target", "label": "normal", "score": 0.6},
            {"machine_type": "fan", "section": "section_00", "domain": "source", "label": "anomaly", "score": 0.5},
            {"machine_type": "fan", "section": "section_00", "domain": "target", "label": "anomaly", "score": 0.3},
        ]
    )


def test_domain_auc_uses_all_anomalies_and_pauc_uses_all_samples() -> None:
    predictions = _one_section_predictions()
    row = compute_section_components(predictions).iloc[0]

    assert row["source_auc"] == pytest.approx(0.5)
    assert row["target_auc"] == pytest.approx(0.0)

    expected_pauc = roc_auc_score(
        np.array([0, 0, 1, 1]),
        np.array([0.4, 0.6, 0.5, 0.3]),
        max_fpr=0.1,
    )
    assert row["pauc"] == pytest.approx(expected_pauc)
    assert row["n_source_normal"] == 1
    assert row["n_target_normal"] == 1
    assert row["n_anomaly"] == 2


def test_official_omega_is_direct_harmonic_mean_of_all_21_components() -> None:
    components = pd.DataFrame(
        {
            "machine_type": [f"machine_{index}" for index in range(7)],
            "section": ["section_00"] * 7,
            "source_auc": np.linspace(0.55, 0.91, 7),
            "target_auc": np.linspace(0.61, 0.83, 7),
            "pauc": np.linspace(0.52, 0.74, 7),
        }
    )
    values = components[["source_auc", "target_auc", "pauc"]].to_numpy().reshape(-1)
    expected = 21.0 / np.sum(1.0 / values)

    actual = official_omega_from_components(components, expected_sections=7)
    mean_per_section = np.mean(
        [harmonic_mean(row) for row in components[["source_auc", "target_auc", "pauc"]].to_numpy()]
    )
    assert actual == pytest.approx(expected)
    assert actual != pytest.approx(mean_per_section)


def test_metrics_are_invariant_to_positive_affine_score_transform() -> None:
    predictions = _one_section_predictions()
    original = compute_official_metrics(predictions)
    transformed = predictions.assign(score=predictions["score"] * 7.5 + 13.0)
    scaled = compute_official_metrics(transformed)

    np.testing.assert_allclose(
        original.components[["source_auc", "target_auc", "pauc"]],
        scaled.components[["source_auc", "target_auc", "pauc"]],
    )
    assert original.omega == pytest.approx(scaled.omega)

