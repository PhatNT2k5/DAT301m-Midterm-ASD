from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from asd_next_step.calibration import RobustDomainCalibrator  # noqa: E402


def test_small_target_statistics_shrink_to_pooled_and_scale_stays_positive() -> None:
    domains = np.array(["source"] * 8 + ["target"] * 2)
    source_scores = np.zeros(10, dtype=np.float32)
    target_scores = np.array([0, 1, 2, 3, 4, 5, 6, 7, 10, 14], dtype=np.float32)
    clip_ids = np.array([f"clip_{index}" for index in range(10)])

    calibrator = RobustDomainCalibrator(shrinkage_strength=20.0, min_scale=1e-6).fit(
        source_scores,
        target_scores,
        domains,
        clip_ids=clip_ids,
    )

    target_stats = calibrator.target_stats_
    assert target_stats.alpha == pytest.approx(2.0 / 22.0)
    assert min(target_stats.domain_median, target_stats.pooled_median) < target_stats.center
    assert target_stats.center < max(target_stats.domain_median, target_stats.pooled_median)
    assert abs(target_stats.center - target_stats.pooled_median) < abs(
        target_stats.domain_median - target_stats.pooled_median
    )
    assert calibrator.source_stats_.scale >= 1e-6
    assert target_stats.scale >= 1e-6


def test_transform_is_domain_agnostic_finite_and_uses_minimum() -> None:
    domains = np.array(["source"] * 4 + ["target"] * 4)
    source_oof = np.array([0.0, 0.2, 0.4, 0.6, 2.0, 2.2, 2.4, 2.6])
    target_oof = np.array([3.0, 3.2, 3.4, 3.6, 0.0, 0.2, 0.4, 0.6])
    calibrator = RobustDomainCalibrator().fit(source_oof, target_oof, domains)

    result = calibrator.transform(
        raw_source=np.array([0.3, 4.0]),
        raw_target=np.array([4.0, 0.3]),
    )
    assert np.all(np.isfinite(result.domain_min))
    np.testing.assert_allclose(
        result.domain_min,
        np.minimum(result.calibrated_source, result.calibrated_target),
    )


def test_fit_rejects_segment_level_duplicates_instead_of_counting_them_as_clips() -> None:
    with pytest.raises(ValueError, match="one row per clip"):
        RobustDomainCalibrator().fit(
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
            ["source", "source", "target", "target"],
            clip_ids=["source_clip", "source_clip", "target_a", "target_b"],
        )

