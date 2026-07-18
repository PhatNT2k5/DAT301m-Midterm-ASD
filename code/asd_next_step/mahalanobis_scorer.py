from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.covariance import LedoitWolf

from .memory_bank import DomainScorePair, MemoryBank


def _matrix(vectors: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


class PooledMahalanobisScorer:
    """Ledoit-Wolf pooled precision with domain-specific normal means."""

    def fit(
        self,
        source_vectors: np.ndarray | MemoryBank,
        target_vectors: np.ndarray | MemoryBank,
        *,
        source_clip_ids: Sequence[str] | np.ndarray | None = None,
        target_clip_ids: Sequence[str] | np.ndarray | None = None,
    ) -> "PooledMahalanobisScorer":
        del source_clip_ids, target_clip_ids
        source_array = source_vectors.vectors if isinstance(source_vectors, MemoryBank) else source_vectors
        target_array = target_vectors.vectors if isinstance(target_vectors, MemoryBank) else target_vectors
        source = _matrix(source_array, name="source_vectors")
        target = _matrix(target_array, name="target_vectors")
        if source.shape[1] != target.shape[1]:
            raise ValueError("Source and target samples must have the same feature dimension")

        pooled = np.concatenate([source, target], axis=0).astype(np.float64, copy=False)
        if pooled.shape[0] < 2:
            raise ValueError("At least two pooled samples are required")
        estimator = LedoitWolf(store_precision=True, assume_centered=False).fit(pooled)
        self.estimator_ = estimator
        self.precision_ = np.asarray(estimator.precision_, dtype=np.float64)
        self.covariance_ = np.asarray(estimator.covariance_, dtype=np.float64)
        self.source_mean_ = np.mean(source, axis=0, dtype=np.float64)
        self.target_mean_ = np.mean(target, axis=0, dtype=np.float64)
        self.n_features_in_ = int(source.shape[1])
        return self

    def score(
        self,
        vectors: np.ndarray,
        *,
        query_clip_ids: Sequence[str] | np.ndarray | None = None,
        exclude_same_clip: bool = True,
    ) -> DomainScorePair:
        del query_clip_ids, exclude_same_clip
        if not hasattr(self, "precision_"):
            raise RuntimeError("PooledMahalanobisScorer must be fitted before scoring")
        queries = _matrix(vectors, name="vectors").astype(np.float64, copy=False)
        if queries.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {queries.shape[1]}")
        source_delta = queries - self.source_mean_
        target_delta = queries - self.target_mean_
        source_scores = np.einsum(
            "ij,jk,ik->i", source_delta, self.precision_, source_delta, optimize=True
        )
        target_scores = np.einsum(
            "ij,jk,ik->i", target_delta, self.precision_, target_delta, optimize=True
        )
        source_scores = np.maximum(source_scores, 0.0).astype(np.float32)
        target_scores = np.maximum(target_scores, 0.0).astype(np.float32)
        return DomainScorePair(source=source_scores, target=target_scores)


def score_pooled_mahalanobis(
    query_vectors: np.ndarray,
    source_vectors: np.ndarray,
    target_vectors: np.ndarray,
) -> DomainScorePair:
    return PooledMahalanobisScorer().fit(source_vectors, target_vectors).score(query_vectors)

