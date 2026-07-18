from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def _score_vector(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        raise ValueError("At least one ensemble weight is required")
    parsed = {str(name): float(value) for name, value in weights.items()}
    if any(not np.isfinite(value) or value < 0.0 for value in parsed.values()):
        raise ValueError("Ensemble weights must be finite and non-negative")
    if not np.isclose(sum(parsed.values()), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Ensemble weights must sum to 1")
    return parsed


class EmpiricalCDF:
    """Frozen empirical CDF fitted from normal-train OOF scores only."""

    def fit(self, reference_scores: Sequence[float] | np.ndarray) -> "EmpiricalCDF":
        reference = _score_vector(reference_scores, name="reference_scores")
        self.sorted_reference_ = np.sort(reference)
        self.n_reference_ = int(reference.size)
        return self

    def transform(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        if not hasattr(self, "sorted_reference_"):
            raise RuntimeError("EmpiricalCDF must be fitted before transform")
        values = _score_vector(scores, name="scores")
        counts = np.searchsorted(self.sorted_reference_, values, side="right")
        return (counts / self.n_reference_).astype(np.float32)

    def fit_transform(self, reference_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.fit(reference_scores).transform(reference_scores)


def empirical_cdf_scores(
    reference_scores: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> np.ndarray:
    return EmpiricalCDF().fit(reference_scores).transform(scores)


def weighted_rank_ensemble(
    rank_scores: Mapping[str, Sequence[float] | np.ndarray],
    weights: Mapping[str, float],
) -> np.ndarray:
    parsed_weights = _validate_weights(weights)
    if set(rank_scores) != set(parsed_weights):
        raise ValueError("rank_scores and weights must contain exactly the same backend names")

    arrays = {
        name: _score_vector(rank_scores[name], name=f"rank_scores[{name!r}]")
        for name in parsed_weights
    }
    shapes = {array.shape for array in arrays.values()}
    if len(shapes) != 1:
        raise ValueError("All backend rank-score arrays must have the same shape")
    for name, array in arrays.items():
        if np.any(array < 0.0) or np.any(array > 1.0):
            raise ValueError(f"rank_scores[{name!r}] must lie in [0, 1]")

    result = np.zeros(next(iter(arrays.values())).shape, dtype=np.float64)
    for name, weight in parsed_weights.items():
        result += weight * arrays[name]
    return result.astype(np.float32)


@dataclass(frozen=True)
class RankEnsembleResult:
    ranks: Mapping[str, np.ndarray]
    final_score: np.ndarray

    def __post_init__(self) -> None:
        ranks = {name: np.asarray(values, dtype=np.float32) for name, values in self.ranks.items()}
        final_score = np.asarray(self.final_score, dtype=np.float32)
        if final_score.ndim != 1:
            raise ValueError("final_score must be one-dimensional")
        if any(values.shape != final_score.shape for values in ranks.values()):
            raise ValueError("Every rank vector must have the same shape as final_score")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "final_score", final_score)


class RankScoreEnsembler:
    """Rank-normalize each backend against frozen OOF references, then combine."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        self.weights = _validate_weights(weights)

    def fit(
        self,
        oof_scores_by_backend: Mapping[str, Sequence[float] | np.ndarray],
    ) -> "RankScoreEnsembler":
        if set(oof_scores_by_backend) != set(self.weights):
            raise ValueError("OOF references must match the configured backend names")
        self.cdfs_ = {
            name: EmpiricalCDF().fit(oof_scores_by_backend[name]) for name in self.weights
        }
        return self

    def transform(
        self,
        scores_by_backend: Mapping[str, Sequence[float] | np.ndarray],
    ) -> RankEnsembleResult:
        if not hasattr(self, "cdfs_"):
            raise RuntimeError("RankScoreEnsembler must be fitted before transform")
        if set(scores_by_backend) != set(self.weights):
            raise ValueError("Scores must match the configured backend names")
        ranks = {
            name: self.cdfs_[name].transform(scores_by_backend[name]) for name in self.weights
        }
        return RankEnsembleResult(
            ranks=ranks,
            final_score=weighted_rank_ensemble(ranks, self.weights),
        )

    def fit_transform(
        self,
        oof_scores_by_backend: Mapping[str, Sequence[float] | np.ndarray],
    ) -> RankEnsembleResult:
        return self.fit(oof_scores_by_backend).transform(oof_scores_by_backend)

