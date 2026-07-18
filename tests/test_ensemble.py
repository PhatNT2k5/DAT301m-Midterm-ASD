from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from asd_next_step.ensemble import (  # noqa: E402
    EmpiricalCDF,
    RankScoreEnsembler,
    weighted_rank_ensemble,
)


def test_empirical_rank_uses_frozen_oof_reference_not_test_batch() -> None:
    cdf = EmpiricalCDF().fit([0.0, 1.0, 2.0])
    alone = cdf.transform([1.5])[0]
    in_different_test_batch = cdf.transform([-100.0, 1.5, 100.0])[1]
    assert alone == pytest.approx(2.0 / 3.0)
    assert in_different_test_batch == pytest.approx(alone)


def test_rank_ensemble_validates_weights() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        RankScoreEnsembler({"knn": 0.6, "mahalanobis": 0.6})
    with pytest.raises(ValueError, match="non-negative"):
        weighted_rank_ensemble(
            {"knn": np.array([0.2]), "mahalanobis": np.array([0.4])},
            {"knn": 1.2, "mahalanobis": -0.2},
        )


def test_higher_backend_scores_remain_more_anomalous_after_weighted_ranks() -> None:
    ensembler = RankScoreEnsembler({"knn": 0.5, "mahalanobis": 0.5}).fit(
        {
            "knn": np.array([0.0, 1.0, 2.0, 3.0]),
            "mahalanobis": np.array([10.0, 20.0, 30.0, 40.0]),
        }
    )
    result = ensembler.transform(
        {
            "knn": np.array([0.5, 2.5, 9.0]),
            "mahalanobis": np.array([15.0, 35.0, 90.0]),
        }
    )

    assert set(result.ranks) == {"knn", "mahalanobis"}
    assert np.all((result.final_score >= 0.0) & (result.final_score <= 1.0))
    assert np.all(np.diff(result.final_score) > 0.0)
    np.testing.assert_allclose(
        result.final_score,
        0.5 * result.ranks["knn"] + 0.5 * result.ranks["mahalanobis"],
    )

