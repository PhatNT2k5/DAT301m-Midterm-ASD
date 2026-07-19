"""Leakage-safe PCA, Memory Bank, calibration, and ensemble orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .calibration import CalibratedDomainScores, RobustDomainCalibrator, make_group_folds
from .config import BestConfig, output_dirs
from .embeddings import ScaleEmbeddings
from .ensemble import EmpiricalCDF, weighted_rank_ensemble
from .knn_scorer import CosineKNNScorer
from .mahalanobis_scorer import PooledMahalanobisScorer
from .memory_bank import DomainScorePair, MemoryBank
from .pca_projection import PCAProjection
from .predictions import apply_decision, threshold_from_oof


@dataclass(frozen=True)
class BackendClipScores:
    raw_source: np.ndarray
    raw_target: np.ndarray
    calibrated_source: np.ndarray
    calibrated_target: np.ndarray
    domain_score: np.ndarray
    rank_score: np.ndarray

    def __post_init__(self) -> None:
        arrays = [
            np.asarray(getattr(self, name), dtype=np.float32)
            for name in (
                "raw_source",
                "raw_target",
                "calibrated_source",
                "calibrated_target",
                "domain_score",
                "rank_score",
            )
        ]
        if any(array.ndim != 1 for array in arrays):
            raise ValueError("Backend clip scores must be one-dimensional")
        if len({array.shape for array in arrays}) != 1:
            raise ValueError("Backend clip scores must have matching shapes")
        if any(not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Backend clip scores must be finite")
        if np.any(arrays[-1] < 0.0) or np.any(arrays[-1] > 1.0):
            raise ValueError("Rank scores must lie in [0, 1]")


@dataclass(frozen=True)
class ScaleScoreResult:
    scale: str
    clip_ids: np.ndarray
    domains: np.ndarray
    labels: np.ndarray
    sections: np.ndarray
    file_paths: np.ndarray
    file_names: np.ndarray
    knn: BackendClipScores
    mahalanobis: BackendClipScores
    ensemble_score: np.ndarray
    oof_clip_ids: np.ndarray
    oof_knn_rank: np.ndarray
    oof_mahalanobis_rank: np.ndarray
    oof_ensemble_score: np.ndarray
    effective_pca_dim: int

    def __post_init__(self) -> None:
        count = len(self.clip_ids)
        for name in ("domains", "labels", "sections", "file_paths", "file_names"):
            if len(getattr(self, name)) != count:
                raise ValueError(f"{name} is not aligned with clip_ids")
        if len(self.knn.rank_score) != count or len(self.mahalanobis.rank_score) != count:
            raise ValueError("Backend scores are not aligned with test clips")
        if len(self.ensemble_score) != count:
            raise ValueError("ensemble_score is not aligned with test clips")


@dataclass(frozen=True)
class MachineScoreResult:
    predictions: pd.DataFrame
    oof_final_scores: np.ndarray
    threshold: float
    scale_results: Mapping[str, ScaleScoreResult]
    effective_pca_dims: Mapping[str, int]


def reweight_scale_result(
    result: ScaleScoreResult,
    knn_ensemble_weight: float,
) -> ScaleScoreResult:
    """Recombine cached backend ranks without refitting a representation scale."""

    if isinstance(knn_ensemble_weight, (bool, np.bool_)):
        raise ValueError("knn_ensemble_weight must be a finite number in (0, 1]")
    try:
        weight = float(knn_ensemble_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("knn_ensemble_weight must be a finite number in (0, 1]") from exc
    if not np.isfinite(weight) or not 0.0 < weight <= 1.0:
        raise ValueError("knn_ensemble_weight must be a finite number in (0, 1]")

    weights = {"knn": weight, "mahalanobis": 1.0 - weight}
    return replace(
        result,
        ensemble_score=weighted_rank_ensemble(
            {
                "knn": result.knn.rank_score,
                "mahalanobis": result.mahalanobis.rank_score,
            },
            weights,
        ),
        oof_ensemble_score=weighted_rank_ensemble(
            {
                "knn": result.oof_knn_rank,
                "mahalanobis": result.oof_mahalanobis_rank,
            },
            weights,
        ),
    )


def _ordered_unique(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values).astype(str)
    _, first = np.unique(values, return_index=True)
    return values[np.sort(first)]


def _clip_metadata(scale: ScaleEmbeddings, ordered_ids: np.ndarray | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "clip_id": scale.clip_ids.astype(str),
            "domain": scale.domains.astype(str),
            "label": scale.labels.astype(str),
            "section": scale.sections.astype(str),
            "file_path": scale.file_paths.astype(str),
            "file_name": scale.file_names.astype(str),
        }
    ).drop_duplicates(subset="clip_id", keep="first")
    if ordered_ids is None:
        ordered_ids = _ordered_unique(scale.clip_ids)
    frame = frame.set_index("clip_id").loc[list(ordered_ids)].reset_index()
    return frame


def _aggregate_by_clip(
    values: np.ndarray,
    clip_ids: np.ndarray,
    ordered_ids: np.ndarray,
    top_k_ratio: float,
) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64)
    ids = np.asarray(clip_ids).astype(str)
    if scores.shape != ids.shape:
        raise ValueError("Segment scores and clip IDs must have matching shapes")
    if not 0.0 < top_k_ratio <= 1.0:
        raise ValueError("top_k_ratio must be in (0, 1]")
    aggregated = np.empty(len(ordered_ids), dtype=np.float32)
    for index, clip_id in enumerate(ordered_ids):
        clip_scores = scores[ids == str(clip_id)]
        if clip_scores.size == 0:
            raise ValueError(f"No scores found for clip {clip_id}")
        k = max(1, int(np.ceil(clip_scores.size * top_k_ratio)))
        largest = np.partition(clip_scores, clip_scores.size - k)[-k:]
        aggregated[index] = float(np.mean(largest))
    return aggregated


def _aggregate_pair(
    pair: DomainScorePair,
    clip_ids: np.ndarray,
    ordered_ids: np.ndarray,
    top_k_ratio: float,
) -> DomainScorePair:
    return DomainScorePair(
        source=_aggregate_by_clip(pair.source, clip_ids, ordered_ids, top_k_ratio),
        target=_aggregate_by_clip(pair.target, clip_ids, ordered_ids, top_k_ratio),
    )


def _fit_scorers(
    train_vectors: np.ndarray,
    train_clip_ids: np.ndarray,
    train_domains: np.ndarray,
    pca_dim: int,
    knn_k: int,
    seed: int,
) -> tuple[PCAProjection, CosineKNNScorer, PooledMahalanobisScorer, np.ndarray, np.ndarray]:
    projection = PCAProjection(requested_dim=pca_dim, random_state=seed).fit(train_vectors)
    train_maha = projection.transform(train_vectors, post_l2=False)
    train_knn = projection.transform(train_vectors, post_l2=True)
    source = np.asarray(train_domains).astype(str) == "source"
    target = np.asarray(train_domains).astype(str) == "target"
    if not np.any(source) or not np.any(target):
        raise ValueError("Both source and target normal clips are required")
    knn = CosineKNNScorer(k=knn_k).fit(
        train_knn[source],
        train_knn[target],
        source_clip_ids=train_clip_ids[source],
        target_clip_ids=train_clip_ids[target],
    )
    maha = PooledMahalanobisScorer().fit(train_maha[source], train_maha[target])
    return projection, knn, maha, train_knn, train_maha


def _oof_backend_pairs(
    train: ScaleEmbeddings,
    pca_dim: int,
    knn_k: int,
    folds: int,
    top_k_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, DomainScorePair, DomainScorePair]:
    split_indices = make_group_folds(
        train.clip_ids,
        train.domains,
        n_splits=folds,
        random_state=seed,
    )
    knn_source = np.full(len(train.vectors), np.nan, dtype=np.float32)
    knn_target = np.full(len(train.vectors), np.nan, dtype=np.float32)
    maha_source = np.full(len(train.vectors), np.nan, dtype=np.float32)
    maha_target = np.full(len(train.vectors), np.nan, dtype=np.float32)

    for fit_indices, held_indices in split_indices:
        projection, knn, maha, _, _ = _fit_scorers(
            train.vectors[fit_indices],
            train.clip_ids[fit_indices],
            train.domains[fit_indices],
            pca_dim,
            knn_k,
            seed,
        )
        held_knn = projection.transform(train.vectors[held_indices], post_l2=True)
        held_maha = projection.transform(train.vectors[held_indices], post_l2=False)
        knn_pair = knn.score(
            held_knn,
            query_clip_ids=train.clip_ids[held_indices],
            exclude_same_clip=True,
        )
        maha_pair = maha.score(held_maha)
        knn_source[held_indices], knn_target[held_indices] = knn_pair.source, knn_pair.target
        maha_source[held_indices], maha_target[held_indices] = maha_pair.source, maha_pair.target

    for values in (knn_source, knn_target, maha_source, maha_target):
        if not np.all(np.isfinite(values)):
            raise RuntimeError("OOF scoring failed to fill every normal-training segment")
    ordered_ids = _ordered_unique(train.clip_ids)
    return (
        ordered_ids,
        _clip_metadata(train, ordered_ids)["domain"].to_numpy(dtype=str),
        _aggregate_pair(
            DomainScorePair(knn_source, knn_target),
            train.clip_ids,
            ordered_ids,
            top_k_ratio,
        ),
        _aggregate_pair(
            DomainScorePair(maha_source, maha_target),
            train.clip_ids,
            ordered_ids,
            top_k_ratio,
        ),
    )


def _calibrate_and_rank(
    oof_pair: DomainScorePair,
    test_pair: DomainScorePair,
    oof_domains: np.ndarray,
    oof_clip_ids: np.ndarray,
    config: BestConfig,
) -> tuple[BackendClipScores, np.ndarray, RobustDomainCalibrator, EmpiricalCDF]:
    calibrator = RobustDomainCalibrator(
        shrinkage_strength=config.calibration.shrinkage_strength,
        min_scale=config.calibration.minimum_scale,
    ).fit(
        oof_pair.source,
        oof_pair.target,
        oof_domains,
        clip_ids=oof_clip_ids,
    )
    oof_calibrated = calibrator.transform(oof_pair.source, oof_pair.target)
    test_calibrated = calibrator.transform(test_pair.source, test_pair.target)
    cdf = EmpiricalCDF().fit(oof_calibrated.domain_min)
    oof_rank = cdf.transform(oof_calibrated.domain_min)
    test_rank = cdf.transform(test_calibrated.domain_min)
    result = BackendClipScores(
        raw_source=test_calibrated.raw_source,
        raw_target=test_calibrated.raw_target,
        calibrated_source=test_calibrated.calibrated_source,
        calibrated_target=test_calibrated.calibrated_target,
        domain_score=test_calibrated.domain_min,
        rank_score=test_rank,
    )
    return result, oof_rank, calibrator, cdf


def _memory_records(train: ScaleEmbeddings, machine: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "machine_type": machine,
            "section": train.sections,
            "domain": train.domains,
            "clip_id": train.clip_ids,
            "segment_start": train.segment_starts,
            "segment_end": train.segment_ends,
            "representation_scale": train.scale,
            "label": train.labels,
            "split": "train",
            "supplemental": False,
        }
    )


def _save_scale_artifacts(
    dataset_key: str,
    machine: str,
    train: ScaleEmbeddings,
    projection: PCAProjection,
    train_knn: np.ndarray,
    train_maha: np.ndarray,
    knn_calibrator: RobustDomainCalibrator,
    maha_calibrator: RobustDomainCalibrator,
    knn_cdf: EmpiricalCDF,
    maha_cdf: EmpiricalCDF,
    config: BestConfig,
    root: Path | None,
) -> None:
    dirs = output_dirs(root=root) if root is not None else output_dirs()
    stem = f"{dataset_key}_{machine}_{train.scale}_{config.config_id}"
    model = projection.model_
    np.savez_compressed(
        dirs["projections"] / f"{stem}.npz",
        components=np.asarray(model.components_, dtype=np.float32),
        mean=np.asarray(model.mean_, dtype=np.float32),
        explained_variance=np.asarray(model.explained_variance_, dtype=np.float32),
        requested_dim=np.int32(projection.requested_dim),
        effective_dim=np.int32(projection.effective_dim_),
    )
    metadata = _memory_records(train, machine)
    source_mask = metadata["domain"].to_numpy(dtype=str) == "source"
    np.savez_compressed(
        dirs["memory_banks"] / f"{stem}.npz",
        source_maha_vectors=np.asarray(train_maha[source_mask], dtype=np.float32),
        target_maha_vectors=np.asarray(train_maha[~source_mask], dtype=np.float32),
        source_knn_vectors=np.asarray(train_knn[source_mask], dtype=np.float32),
        target_knn_vectors=np.asarray(train_knn[~source_mask], dtype=np.float32),
        source_clip_ids=metadata.loc[source_mask, "clip_id"].to_numpy(dtype=str),
        target_clip_ids=metadata.loc[~source_mask, "clip_id"].to_numpy(dtype=str),
        source_sections=metadata.loc[source_mask, "section"].to_numpy(dtype=str),
        target_sections=metadata.loc[~source_mask, "section"].to_numpy(dtype=str),
        source_segment_starts=metadata.loc[source_mask, "segment_start"].to_numpy(dtype=np.float32),
        target_segment_starts=metadata.loc[~source_mask, "segment_start"].to_numpy(dtype=np.float32),
        source_segment_ends=metadata.loc[source_mask, "segment_end"].to_numpy(dtype=np.float32),
        target_segment_ends=metadata.loc[~source_mask, "segment_end"].to_numpy(dtype=np.float32),
        machine_type=np.asarray(machine),
        representation_scale=np.asarray(train.scale),
    )

    def stats(calibrator: RobustDomainCalibrator, prefix: str) -> dict[str, object]:
        return {
            f"{prefix}_source": asdict(calibrator.source_stats_),
            f"{prefix}_target": asdict(calibrator.target_stats_),
        }

    payload = {
        "dataset": dataset_key,
        "machine_type": machine,
        "scale": train.scale,
        "config_id": config.config_id,
        **stats(knn_calibrator, "knn"),
        **stats(maha_calibrator, "mahalanobis"),
    }
    (dirs["calibration"] / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    np.savez_compressed(
        dirs["calibration"] / f"{stem}_ecdf.npz",
        knn_oof_reference=np.asarray(knn_cdf.sorted_reference_, dtype=np.float32),
        maha_oof_reference=np.asarray(maha_cdf.sorted_reference_, dtype=np.float32),
    )


def score_scale(
    train: ScaleEmbeddings,
    test: ScaleEmbeddings,
    config: BestConfig,
    dataset_key: str,
    machine: str,
    save_artifacts: bool = False,
    output_root: Path | None = None,
) -> ScaleScoreResult:
    if train.scale != test.scale:
        raise ValueError("Train and test representation scales must match")
    normalized_train_labels = np.char.lower(np.asarray(train.labels, dtype=str))
    if not set(normalized_train_labels).issubset({"normal", "0", "false"}):
        invalid = sorted(set(normalized_train_labels).difference({"normal", "0", "false"}))
        raise ValueError(
            "PCA, OOF scorers, and Memory Banks reject anomaly/non-normal training clips; "
            f"found labels {invalid}"
        )
    top_k_ratio = config.local_top_k_ratio if train.scale == "local" else 1.0
    oof_ids, oof_domains, oof_knn_pair, oof_maha_pair = _oof_backend_pairs(
        train,
        pca_dim=config.pca_dim,
        knn_k=config.knn_k,
        folds=config.calibration.folds,
        top_k_ratio=top_k_ratio,
        seed=config.seed,
    )
    projection, knn_scorer, maha_scorer, train_knn, train_maha = _fit_scorers(
        train.vectors,
        train.clip_ids,
        train.domains,
        config.pca_dim,
        config.knn_k,
        config.seed,
    )

    # Construct the two domain Memory Banks explicitly so provenance validation
    # catches accidental anomaly, test, or supplemental inclusion.
    metadata = _memory_records(train, machine)
    knn_bank = MemoryBank(train_knn, metadata)
    maha_bank = MemoryBank(train_maha, metadata)
    source_knn = knn_bank.domains == "source"
    source_maha = maha_bank.domains == "source"
    knn_scorer.fit(knn_bank.subset(source_knn), knn_bank.subset(~source_knn))
    maha_scorer.fit(maha_bank.subset(source_maha), maha_bank.subset(~source_maha))

    test_knn = projection.transform(test.vectors, post_l2=True)
    test_maha = projection.transform(test.vectors, post_l2=False)
    segment_knn = knn_scorer.score(test_knn, exclude_same_clip=False)
    segment_maha = maha_scorer.score(test_maha, exclude_same_clip=False)
    test_ids = _ordered_unique(test.clip_ids)
    test_knn_pair = _aggregate_pair(segment_knn, test.clip_ids, test_ids, top_k_ratio)
    test_maha_pair = _aggregate_pair(segment_maha, test.clip_ids, test_ids, top_k_ratio)

    knn_result, oof_knn_rank, knn_calibrator, knn_cdf = _calibrate_and_rank(
        oof_knn_pair, test_knn_pair, oof_domains, oof_ids, config
    )
    maha_result, oof_maha_rank, maha_calibrator, maha_cdf = _calibrate_and_rank(
        oof_maha_pair, test_maha_pair, oof_domains, oof_ids, config
    )
    weights = {
        "knn": config.knn_ensemble_weight,
        "mahalanobis": 1.0 - config.knn_ensemble_weight,
    }
    ensemble_score = weighted_rank_ensemble(
        {"knn": knn_result.rank_score, "mahalanobis": maha_result.rank_score}, weights
    )
    oof_ensemble = weighted_rank_ensemble(
        {"knn": oof_knn_rank, "mahalanobis": oof_maha_rank}, weights
    )

    if save_artifacts:
        _save_scale_artifacts(
            dataset_key,
            machine,
            train,
            projection,
            train_knn,
            train_maha,
            knn_calibrator,
            maha_calibrator,
            knn_cdf,
            maha_cdf,
            config,
            output_root,
        )
    clip_table = _clip_metadata(test, test_ids)
    return ScaleScoreResult(
        scale=train.scale,
        clip_ids=test_ids,
        domains=clip_table["domain"].to_numpy(dtype=str),
        labels=clip_table["label"].to_numpy(dtype=str),
        sections=clip_table["section"].to_numpy(dtype=str),
        file_paths=clip_table["file_path"].to_numpy(dtype=str),
        file_names=clip_table["file_name"].to_numpy(dtype=str),
        knn=knn_result,
        mahalanobis=maha_result,
        ensemble_score=ensemble_score,
        oof_clip_ids=oof_ids,
        oof_knn_rank=oof_knn_rank,
        oof_mahalanobis_rank=oof_maha_rank,
        oof_ensemble_score=oof_ensemble,
        effective_pca_dim=projection.effective_dim_,
    )


def _reorder(result: ScaleScoreResult, clip_ids: np.ndarray) -> ScaleScoreResult:
    if np.array_equal(result.clip_ids.astype(str), clip_ids.astype(str)):
        return result
    lookup = {str(value): index for index, value in enumerate(result.clip_ids)}
    try:
        order = np.asarray([lookup[str(value)] for value in clip_ids], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Representation scales do not contain the same clips: {exc}") from exc

    def backend(values: BackendClipScores) -> BackendClipScores:
        return BackendClipScores(**{
            field: getattr(values, field)[order]
            for field in (
                "raw_source",
                "raw_target",
                "calibrated_source",
                "calibrated_target",
                "domain_score",
                "rank_score",
            )
        })

    return ScaleScoreResult(
        scale=result.scale,
        clip_ids=result.clip_ids[order],
        domains=result.domains[order],
        labels=result.labels[order],
        sections=result.sections[order],
        file_paths=result.file_paths[order],
        file_names=result.file_names[order],
        knn=backend(result.knn),
        mahalanobis=backend(result.mahalanobis),
        ensemble_score=result.ensemble_score[order],
        oof_clip_ids=result.oof_clip_ids,
        oof_knn_rank=result.oof_knn_rank,
        oof_mahalanobis_rank=result.oof_mahalanobis_rank,
        oof_ensemble_score=result.oof_ensemble_score,
        effective_pca_dim=result.effective_pca_dim,
    )


def _weighted_backend(
    active: Mapping[str, ScaleScoreResult],
    scale_weights: Mapping[str, float],
    backend_name: str,
) -> BackendClipScores:
    fields = (
        "raw_source",
        "raw_target",
        "calibrated_source",
        "calibrated_target",
        "domain_score",
        "rank_score",
    )
    return BackendClipScores(**{
        field: sum(
            scale_weights[scale] * getattr(getattr(result, backend_name), field)
            for scale, result in active.items()
        )
        for field in fields
    })


def combine_machine_scores(
    scale_results: Mapping[str, ScaleScoreResult],
    config: BestConfig,
) -> MachineScoreResult:
    required_scales = {
        "local": ("local",),
        "global": ("global",),
        "local_global": ("local", "global"),
    }[config.representation_mode]
    missing = set(required_scales).difference(scale_results)
    if missing:
        raise ValueError(f"Missing representation scale results: {sorted(missing)}")
    reference = scale_results[required_scales[0]]
    active = {
        scale: _reorder(scale_results[scale], reference.clip_ids) for scale in required_scales
    }
    if config.representation_mode == "local_global":
        scale_weights = {
            "local": config.local_global_local_weight,
            "global": 1.0 - config.local_global_local_weight,
        }
    else:
        scale_weights = {required_scales[0]: 1.0}

    knn = _weighted_backend(active, scale_weights, "knn")
    maha = _weighted_backend(active, scale_weights, "mahalanobis")
    final_score = weighted_rank_ensemble(
        {"knn": knn.rank_score, "mahalanobis": maha.rank_score},
        {
            "knn": config.knn_ensemble_weight,
            "mahalanobis": 1.0 - config.knn_ensemble_weight,
        },
    )

    oof_reference_ids = active[required_scales[0]].oof_clip_ids.astype(str)
    oof_scale_scores: dict[str, np.ndarray] = {}
    for scale, result in active.items():
        lookup = {str(value): index for index, value in enumerate(result.oof_clip_ids)}
        order = np.asarray([lookup[value] for value in oof_reference_ids], dtype=int)
        oof_scale_scores[scale] = result.oof_ensemble_score[order]
    oof_final = sum(scale_weights[scale] * values for scale, values in oof_scale_scores.items())
    threshold = threshold_from_oof(oof_final, config.calibration.threshold_quantile)
    decisions = apply_decision(final_score, threshold)

    local_score = (
        active["local"].ensemble_score
        if "local" in active
        else np.zeros_like(final_score, dtype=np.float32)
    )
    global_score = (
        active["global"].ensemble_score
        if "global" in active
        else np.zeros_like(final_score, dtype=np.float32)
    )
    predictions = pd.DataFrame(
        {
            "file_name": reference.file_names,
            "file_path": reference.file_paths,
            "machine_type": "",
            "section": reference.sections,
            "known_domain_if_training_or_development": reference.domains,
            "label_if_available": reference.labels,
            "knn_raw_source": knn.raw_source,
            "knn_raw_target": knn.raw_target,
            "knn_cal_source": knn.calibrated_source,
            "knn_cal_target": knn.calibrated_target,
            "knn_domain_score": knn.domain_score,
            "knn_rank_score": knn.rank_score,
            "maha_raw_source": maha.raw_source,
            "maha_raw_target": maha.raw_target,
            "maha_cal_source": maha.calibrated_source,
            "maha_cal_target": maha.calibrated_target,
            "maha_domain_score": maha.domain_score,
            "maha_rank_score": maha.rank_score,
            "local_score": local_score,
            "global_score": global_score,
            "final_anomaly_score": final_score,
            "decision": decisions,
            "config_id": config.config_id,
        }
    )
    return MachineScoreResult(
        predictions=predictions,
        oof_final_scores=np.asarray(oof_final, dtype=np.float32),
        threshold=threshold,
        scale_results=active,
        effective_pca_dims={scale: result.effective_pca_dim for scale, result in active.items()},
    )


def score_machine(
    scales: Mapping[str, tuple[ScaleEmbeddings, ScaleEmbeddings]],
    config: BestConfig,
    dataset_key: str,
    machine: str,
    save_artifacts: bool = False,
    output_root: Path | None = None,
) -> MachineScoreResult:
    config.validate()
    needed = {
        "local": ("local",),
        "global": ("global",),
        "local_global": ("local", "global"),
    }[config.representation_mode]
    missing = sorted(set(needed).difference(scales))
    if missing:
        available = sorted(str(scale) for scale in scales)
        if "global" in missing:
            raise ValueError(
                f"representation_mode={config.representation_mode!r} requires global embeddings, "
                f"but only {available} are available. Extract embeddings with "
                "include_global=True or select representation_mode='local'."
            )
        raise ValueError(
            f"representation_mode={config.representation_mode!r} requires scales {list(needed)}, "
            f"but only {available} are available"
        )
    results = {
        scale: score_scale(
            scales[scale][0],
            scales[scale][1],
            config,
            dataset_key,
            machine,
            save_artifacts=save_artifacts,
            output_root=output_root,
        )
        for scale in needed
    }
    combined = combine_machine_scores(results, config)
    predictions = combined.predictions.copy()
    predictions["machine_type"] = machine
    return MachineScoreResult(
        predictions=predictions,
        oof_final_scores=combined.oof_final_scores,
        threshold=combined.threshold,
        scale_results=combined.scale_results,
        effective_pca_dims=combined.effective_pca_dims,
    )
