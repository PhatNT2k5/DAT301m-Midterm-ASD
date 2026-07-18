from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .memory_bank import DomainScorePair


def _matrix(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("vectors must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError("vectors contain non-finite values")
    return array


def _one_dimensional(values: Sequence[object] | np.ndarray, count: int, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (count,):
        raise ValueError(f"{name} must have one value per row")
    return array


def _scores(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _ordered_unique(values: np.ndarray) -> np.ndarray:
    _, first_indices = np.unique(values, return_index=True)
    return values[np.sort(first_indices)]


@dataclass(frozen=True)
class OOFDomainScores:
    clip_ids: np.ndarray
    domains: np.ndarray
    source: np.ndarray
    target: np.ndarray
    fold_indices: np.ndarray

    def __post_init__(self) -> None:
        clip_ids = np.asarray(self.clip_ids, dtype=object)
        domains = np.char.lower(np.asarray(self.domains, dtype=str))
        source = np.asarray(self.source, dtype=np.float32)
        target = np.asarray(self.target, dtype=np.float32)
        folds = np.asarray(self.fold_indices, dtype=np.int32)
        shape = clip_ids.shape
        if len(shape) != 1 or any(value.shape != shape for value in (domains, source, target, folds)):
            raise ValueError("All OOF score fields must be same-length one-dimensional arrays")
        if len(np.unique(clip_ids)) != clip_ids.size:
            raise ValueError("OOFDomainScores must contain exactly one row per clip")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
            raise ValueError("OOF scores contain non-finite values")
        object.__setattr__(self, "clip_ids", clip_ids)
        object.__setattr__(self, "domains", domains)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "fold_indices", folds)

    @property
    def pair(self) -> DomainScorePair:
        return DomainScorePair(source=self.source, target=self.target)


@dataclass(frozen=True)
class CalibrationStatistics:
    center: float
    scale: float
    domain_median: float
    domain_iqr: float
    pooled_median: float
    pooled_iqr: float
    n_domain: int
    alpha: float


@dataclass(frozen=True)
class CalibratedDomainScores:
    raw_source: np.ndarray
    raw_target: np.ndarray
    calibrated_source: np.ndarray
    calibrated_target: np.ndarray
    domain_min: np.ndarray

    def __post_init__(self) -> None:
        arrays = [np.asarray(value, dtype=np.float32) for value in (
            self.raw_source,
            self.raw_target,
            self.calibrated_source,
            self.calibrated_target,
            self.domain_min,
        )]
        shape = arrays[0].shape
        if len(shape) != 1 or any(value.shape != shape for value in arrays[1:]):
            raise ValueError("All calibrated score fields must be same-length vectors")
        if any(not np.all(np.isfinite(value)) for value in arrays):
            raise ValueError("Calibrated scores contain non-finite values")
        for field, value in zip(
            ("raw_source", "raw_target", "calibrated_source", "calibrated_target", "domain_min"),
            arrays,
        ):
            object.__setattr__(self, field, value)


class _DomainScorer(Protocol):
    def fit(
        self,
        source_vectors: np.ndarray,
        target_vectors: np.ndarray,
        *,
        source_clip_ids: np.ndarray | None = None,
        target_clip_ids: np.ndarray | None = None,
    ) -> "_DomainScorer": ...

    def score(
        self,
        vectors: np.ndarray,
        *,
        query_clip_ids: np.ndarray | None = None,
        exclude_same_clip: bool = True,
    ) -> DomainScorePair: ...


def make_group_folds(
    clip_ids: Sequence[str] | np.ndarray,
    domains: Sequence[str] | np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return stratified train/held-out row indices without splitting a clip."""

    if isinstance(n_splits, bool) or int(n_splits) != n_splits or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least two")
    ids = np.asarray(clip_ids, dtype=str)
    domain_values = np.char.lower(np.asarray(domains, dtype=str))
    if ids.ndim != 1 or domain_values.shape != ids.shape or ids.size == 0:
        raise ValueError("clip_ids and domains must be non-empty same-length vectors")
    if not set(domain_values).issubset({"source", "target"}):
        raise ValueError("domains must contain only source or target")

    unique_ids = _ordered_unique(ids)
    group_domains: list[str] = []
    for clip_id in unique_ids:
        observed = np.unique(domain_values[ids == clip_id])
        if observed.size != 1:
            raise ValueError(f"clip_id={clip_id!r} appears in more than one domain")
        group_domains.append(str(observed[0]))
    group_domains_array = np.asarray(group_domains, dtype=str)
    domain_counts = np.asarray(
        [np.sum(group_domains_array == domain) for domain in ("source", "target")],
        dtype=np.int64,
    )
    if np.any(domain_counts < 2):
        raise ValueError("At least two source clips and two target clips are required for OOF scoring")
    effective_splits = min(int(n_splits), int(np.min(domain_counts)))

    splitter = StratifiedKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=int(random_state),
    )
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_groups, held_out_groups in splitter.split(unique_ids, group_domains_array):
        train_ids = unique_ids[train_groups]
        held_out_ids = unique_ids[held_out_groups]
        train_indices = np.flatnonzero(np.isin(ids, train_ids))
        held_out_indices = np.flatnonzero(np.isin(ids, held_out_ids))
        if set(ids[train_indices]).intersection(ids[held_out_indices]):
            raise AssertionError("A clip was split across OOF train and held-out rows")
        folds.append((train_indices, held_out_indices))
    return folds


def _top_k_mean(values: np.ndarray, ratio: float) -> float:
    if not 0.0 < ratio <= 1.0:
        raise ValueError("top_k_ratio must be in (0, 1]")
    k = max(1, int(np.ceil(values.size * ratio)))
    return float(np.mean(np.partition(values, values.size - k)[-k:]))


def group_aware_oof_scores(
    vectors: np.ndarray,
    clip_ids: Sequence[str] | np.ndarray,
    domains: Sequence[str] | np.ndarray,
    scorer_factory: Callable[[], _DomainScorer],
    *,
    n_splits: int = 5,
    top_k_ratio: float = 1.0,
    random_state: int = 42,
) -> OOFDomainScores:
    """Cross-fit a scorer by clip, then aggregate held-out segment scores per clip."""

    array = _matrix(vectors)
    ids = _one_dimensional(clip_ids, array.shape[0], name="clip_ids").astype(str)
    domain_values = np.char.lower(
        _one_dimensional(domains, array.shape[0], name="domains").astype(str)
    )
    folds = make_group_folds(ids, domain_values, n_splits=n_splits, random_state=random_state)
    segment_source = np.full(array.shape[0], np.nan, dtype=np.float32)
    segment_target = np.full(array.shape[0], np.nan, dtype=np.float32)
    segment_fold = np.full(array.shape[0], -1, dtype=np.int32)

    for fold_index, (train_indices, held_out_indices) in enumerate(folds):
        train_domains = domain_values[train_indices]
        source_indices = train_indices[train_domains == "source"]
        target_indices = train_indices[train_domains == "target"]
        scorer = scorer_factory()
        scorer.fit(
            array[source_indices],
            array[target_indices],
            source_clip_ids=ids[source_indices],
            target_clip_ids=ids[target_indices],
        )
        fold_scores = scorer.score(
            array[held_out_indices],
            query_clip_ids=ids[held_out_indices],
            exclude_same_clip=True,
        )
        if len(fold_scores) != held_out_indices.size:
            raise ValueError("Scorer returned an unexpected number of held-out scores")
        segment_source[held_out_indices] = fold_scores.source
        segment_target[held_out_indices] = fold_scores.target
        segment_fold[held_out_indices] = fold_index

    if not np.all(np.isfinite(segment_source)) or not np.all(np.isfinite(segment_target)):
        raise RuntimeError("OOF scorer did not produce a finite score for every segment")

    ordered_clips = _ordered_unique(ids)
    clip_domains: list[str] = []
    clip_source: list[float] = []
    clip_target: list[float] = []
    clip_folds: list[int] = []
    for clip_id in ordered_clips:
        mask = ids == clip_id
        observed_domains = np.unique(domain_values[mask])
        observed_folds = np.unique(segment_fold[mask])
        if observed_domains.size != 1 or observed_folds.size != 1:
            raise AssertionError("Clip metadata changed within an OOF group")
        clip_domains.append(str(observed_domains[0]))
        clip_folds.append(int(observed_folds[0]))
        clip_source.append(_top_k_mean(segment_source[mask], top_k_ratio))
        clip_target.append(_top_k_mean(segment_target[mask], top_k_ratio))

    return OOFDomainScores(
        clip_ids=ordered_clips,
        domains=np.asarray(clip_domains, dtype=str),
        source=np.asarray(clip_source, dtype=np.float32),
        target=np.asarray(clip_target, dtype=np.float32),
        fold_indices=np.asarray(clip_folds, dtype=np.int32),
    )


class RobustDomainCalibrator:
    """Robust source/target score calibration with clip-count shrinkage."""

    def __init__(self, shrinkage_strength: float = 20.0, min_scale: float = 1e-6) -> None:
        if shrinkage_strength < 0:
            raise ValueError("shrinkage_strength must be non-negative")
        if min_scale <= 0:
            raise ValueError("min_scale must be positive")
        self.shrinkage_strength = float(shrinkage_strength)
        self.min_scale = float(min_scale)

    @staticmethod
    def _iqr(values: np.ndarray) -> float:
        q25, q75 = np.percentile(values, [25.0, 75.0])
        return float(q75 - q25)

    def _fit_statistics(self, values: np.ndarray, domain_mask: np.ndarray) -> CalibrationStatistics:
        domain_values = values[domain_mask]
        if domain_values.size == 0:
            raise ValueError("Each calibration domain must contain at least one clip")
        domain_median = float(np.median(domain_values))
        domain_iqr = self._iqr(domain_values)
        pooled_median = float(np.median(values))
        pooled_iqr = self._iqr(values)
        count = int(domain_values.size)
        denominator = count + self.shrinkage_strength
        alpha = float(count / denominator) if denominator > 0 else 1.0
        center = alpha * domain_median + (1.0 - alpha) * pooled_median
        scale = alpha * domain_iqr + (1.0 - alpha) * pooled_iqr
        return CalibrationStatistics(
            center=float(center),
            scale=float(max(scale, self.min_scale)),
            domain_median=domain_median,
            domain_iqr=domain_iqr,
            pooled_median=pooled_median,
            pooled_iqr=pooled_iqr,
            n_domain=count,
            alpha=alpha,
        )

    def fit(
        self,
        oof_source: Sequence[float] | np.ndarray,
        oof_target: Sequence[float] | np.ndarray,
        domains: Sequence[str] | np.ndarray,
        *,
        clip_ids: Sequence[str] | np.ndarray | None = None,
    ) -> "RobustDomainCalibrator":
        source = _scores(oof_source, name="oof_source")
        target = _scores(oof_target, name="oof_target")
        if source.shape != target.shape:
            raise ValueError("oof_source and oof_target must have the same shape")
        domain_values = np.char.lower(
            _one_dimensional(domains, source.size, name="domains").astype(str)
        )
        if not set(domain_values).issubset({"source", "target"}):
            raise ValueError("domains must contain only source or target")
        if clip_ids is not None:
            ids = _one_dimensional(clip_ids, source.size, name="clip_ids").astype(str)
            if np.unique(ids).size != ids.size:
                raise ValueError("Calibration inputs must already be aggregated to one row per clip")

        self.source_stats_ = self._fit_statistics(source, domain_values == "source")
        self.target_stats_ = self._fit_statistics(target, domain_values == "target")
        self.n_calibration_clips_ = int(source.size)
        return self

    def fit_from_oof(self, oof_scores: OOFDomainScores) -> "RobustDomainCalibrator":
        return self.fit(
            oof_scores.source,
            oof_scores.target,
            oof_scores.domains,
            clip_ids=oof_scores.clip_ids,
        )

    def transform(
        self,
        raw_source: Sequence[float] | np.ndarray,
        raw_target: Sequence[float] | np.ndarray,
    ) -> CalibratedDomainScores:
        if not hasattr(self, "source_stats_"):
            raise RuntimeError("RobustDomainCalibrator must be fitted before transform")
        source = _scores(raw_source, name="raw_source")
        target = _scores(raw_target, name="raw_target")
        if source.shape != target.shape:
            raise ValueError("raw_source and raw_target must have the same shape")
        calibrated_source = (source - self.source_stats_.center) / self.source_stats_.scale
        calibrated_target = (target - self.target_stats_.center) / self.target_stats_.scale
        domain_min = np.minimum(calibrated_source, calibrated_target)
        return CalibratedDomainScores(
            raw_source=source.astype(np.float32),
            raw_target=target.astype(np.float32),
            calibrated_source=calibrated_source.astype(np.float32),
            calibrated_target=calibrated_target.astype(np.float32),
            domain_min=domain_min.astype(np.float32),
        )

    def fit_transform(
        self,
        oof_source: Sequence[float] | np.ndarray,
        oof_target: Sequence[float] | np.ndarray,
        domains: Sequence[str] | np.ndarray,
        *,
        clip_ids: Sequence[str] | np.ndarray | None = None,
    ) -> CalibratedDomainScores:
        return self.fit(
            oof_source,
            oof_target,
            domains,
            clip_ids=clip_ids,
        ).transform(oof_source, oof_target)

