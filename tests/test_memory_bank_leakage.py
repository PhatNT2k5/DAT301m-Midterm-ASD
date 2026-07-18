from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from asd_next_step.calibration import group_aware_oof_scores  # noqa: E402
from asd_next_step.knn_scorer import CosineKNNScorer  # noqa: E402
from asd_next_step.mahalanobis_scorer import PooledMahalanobisScorer  # noqa: E402
from asd_next_step.memory_bank import DomainScorePair, MemoryBank  # noqa: E402
from asd_next_step.pca_projection import PCAProjection  # noqa: E402


def test_knn_excludes_every_segment_from_the_same_clip() -> None:
    source_vectors = np.array(
        [
            [1.0, 0.0],
            [0.999, 0.001],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    target_vectors = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float32)
    scorer = CosineKNNScorer(k=1).fit(
        source_vectors,
        target_vectors,
        source_clip_ids=["clip_a", "clip_a", "clip_b"],
        target_clip_ids=["clip_c", "clip_d"],
    )
    query = np.array([[1.0, 0.0]], dtype=np.float32)

    leaked = scorer.score(query, query_clip_ids=["clip_a"], exclude_same_clip=False)
    excluded = scorer.score(query, query_clip_ids=["clip_a"], exclude_same_clip=True)
    assert leaked.source[0] == pytest.approx(0.0, abs=1e-7)
    assert excluded.source[0] == pytest.approx(1.0, abs=1e-7)


def test_memory_bank_rejects_anomaly_test_and_supplemental_records() -> None:
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    base = dict(clip_ids=["clip"], domains="source")
    with pytest.raises(ValueError, match="anomaly"):
        MemoryBank.from_arrays(vectors, labels="anomaly", **base)
    with pytest.raises(ValueError, match="training clips"):
        MemoryBank.from_arrays(vectors, splits="test", **base)
    with pytest.raises(ValueError, match="Supplemental"):
        MemoryBank.from_arrays(vectors, supplemental=True, **base)


def test_group_oof_never_places_a_clip_in_fit_and_held_out() -> None:
    vectors = np.arange(24, dtype=np.float32).reshape(8, 3) + 1.0
    clip_ids = np.repeat(["s0", "s1", "t0", "t1"], 2)
    domains = np.repeat(["source", "source", "target", "target"], 2)
    fitted_instances: list[object] = []

    class LeakageCheckingScorer:
        def fit(
            self,
            source_vectors: np.ndarray,
            target_vectors: np.ndarray,
            *,
            source_clip_ids: np.ndarray | None = None,
            target_clip_ids: np.ndarray | None = None,
        ) -> "LeakageCheckingScorer":
            del source_vectors, target_vectors
            self.fit_ids = set(source_clip_ids).union(target_clip_ids)
            fitted_instances.append(self)
            return self

        def score(
            self,
            query_vectors: np.ndarray,
            *,
            query_clip_ids: np.ndarray | None = None,
            exclude_same_clip: bool = True,
        ) -> DomainScorePair:
            assert exclude_same_clip
            assert self.fit_ids.isdisjoint(set(query_clip_ids))
            base = np.linalg.norm(query_vectors, axis=1).astype(np.float32)
            return DomainScorePair(source=base, target=base + 1.0)

    result = group_aware_oof_scores(
        vectors,
        clip_ids,
        domains,
        LeakageCheckingScorer,
        n_splits=2,
        top_k_ratio=0.5,
    )
    assert len(fitted_instances) == 2
    assert result.clip_ids.shape == (4,)
    assert np.all(np.isfinite(result.source))


def test_pca_effective_dimension_and_pooled_mahalanobis_are_stable() -> None:
    train = np.array(
        [
            [1.0, 0.0, 0.0, 1.0, 2.0],
            [0.0, 1.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    projector = PCAProjection(requested_dim=8).fit(train)
    assert projector.effective_dim_ == 3
    projected = projector.transform(train)
    cosine_projected = projector.transform(train, post_l2=True)
    np.testing.assert_allclose(np.linalg.norm(cosine_projected, axis=1), 1.0, atol=1e-5)

    scorer = PooledMahalanobisScorer().fit(projected[:2], projected[2:])
    np.testing.assert_allclose(scorer.source_mean_, projected[:2].mean(axis=0))
    np.testing.assert_allclose(scorer.target_mean_, projected[2:].mean(axis=0))
    scores = scorer.score(projected)
    assert scores.source.shape == (4,)
    assert scores.target.shape == (4,)
    assert np.all(np.isfinite(scores.source))

