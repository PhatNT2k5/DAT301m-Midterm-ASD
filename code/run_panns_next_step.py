#!/usr/bin/env python3
"""CLI for the complete frozen-PANNs DCASE 2025 Task 2 next-step pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from asd_next_step.config import (
    DEFAULT_CONFIG_PATH,
    DEVELOPMENT_MACHINES,
    EVALUATION_MACHINES,
    NEXT_STEP_ROOT,
    PANN_CHECKPOINT_PATH,
    BestConfig,
    CalibrationConfig,
    PannsAudioConfig,
    best_config_from_mapping,
    load_best_config,
    load_yaml_config,
    output_dirs,
    search_space_from_mapping,
    write_json_atomic,
)


def _batch_size(value: str) -> int | str:
    if value == "auto":
        return value
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("batch size must be positive or 'auto'")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=_batch_size, default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint", type=Path, default=PANN_CHECKPOINT_PATH)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")


def _add_representation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--local-window", type=float, default=2.0)
    parser.add_argument("--local-hop", type=float, default=1.0)
    parser.add_argument("--include-global", action=argparse.BooleanOptionalAction, default=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DCASE 2025 Task 2 frozen PANNs next-step pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check-env", help="Report environment, dataset, and checkpoint status")
    check.add_argument("--verify-checkpoint", action="store_true")
    check.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail after reporting when PyTorch cannot use a CUDA device",
    )
    check.add_argument("--output", type=Path, default=None)

    smoke = subparsers.add_parser("smoke", help="Run the complete chain on a small Development subset")
    smoke.add_argument("--machine", choices=DEVELOPMENT_MACHINES, default="fan")
    smoke.add_argument("--max-train", type=_positive_int, default=20)
    smoke.add_argument("--max-test", type=_positive_int, default=20)
    smoke.add_argument("--pca-dim", type=_positive_int, default=64)
    smoke.add_argument("--knn-k", type=_positive_int, default=3)
    smoke.add_argument("--download-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    _add_runtime_args(smoke)
    _add_representation_args(smoke)

    extract = subparsers.add_parser("extract-embeddings", help="Extract resumable raw PANNs caches")
    extract.add_argument("--dataset", choices=["development", "additional", "evaluation"], required=True)
    extract.add_argument("--machine", default=None)
    extract.add_argument("--all-machines", action="store_true")
    extract.add_argument("--download-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    _add_runtime_args(extract)
    _add_representation_args(extract)

    search = subparsers.add_parser("search-development", help="Run staged global Development search")
    search.add_argument("--all-machines", action="store_true", required=True)
    search.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    search.add_argument("--metric", choices=["official_omega"], default="official_omega")
    search.add_argument("--seed", type=int, default=42)
    search.add_argument("--max-train", type=_positive_int, default=None)
    search.add_argument("--max-test", type=_positive_int, default=None)
    search.add_argument("--reset-search-progress", action="store_true")
    _add_runtime_args(search)
    _add_representation_args(search)

    development = subparsers.add_parser("run-development", help="Run the frozen best config on Development")
    development.add_argument("--all-machines", action="store_true")
    development.add_argument("--machine", choices=DEVELOPMENT_MACHINES, default=None)
    development.add_argument(
        "--best-config",
        type=Path,
        default=NEXT_STEP_ROOT / "configs" / "best_config.json",
    )
    development.add_argument("--max-train", type=_positive_int, default=None)
    development.add_argument("--max-test", type=_positive_int, default=None)
    _add_runtime_args(development)
    _add_representation_args(development)

    evaluation = subparsers.add_parser("run-evaluation", help="Fit Additional Training and predict Evaluation")
    evaluation.add_argument("--all-machines", action="store_true", required=True)
    evaluation.add_argument(
        "--best-config",
        type=Path,
        default=NEXT_STEP_ROOT / "configs" / "best_config.json",
    )
    evaluation.add_argument("--write-official-files", action="store_true")
    evaluation.add_argument("--max-train", type=_positive_int, default=None)
    evaluation.add_argument("--max-test", type=_positive_int, default=None)
    _add_runtime_args(evaluation)
    _add_representation_args(evaluation)

    evaluator = subparsers.add_parser(
        "evaluate-official",
        help="Evaluate already-frozen Evaluation predictions with the official evaluator",
    )
    evaluator.add_argument("--evaluator-root", type=Path, required=True)
    evaluator.add_argument(
        "--submission-dir", type=Path, default=NEXT_STEP_ROOT / "official_submission"
    )

    subparsers.add_parser(
        "report-midterm-official",
        help="Recompute official Omega from archived Midterm prediction CSVs",
    )

    run_all = subparsers.add_parser("run-all", help="Run every resumable next-step stage")
    run_all.add_argument("--download-if-missing", action="store_true")
    run_all.add_argument("--accept-license", action="store_true")
    run_all.add_argument("--workers", type=_positive_int, default=2)
    run_all.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    run_all.add_argument("--evaluator-root", type=Path, default=None)
    _add_runtime_args(run_all)
    _add_representation_args(run_all)
    return parser


def _audio_config(args: argparse.Namespace) -> PannsAudioConfig:
    config = PannsAudioConfig(
        local_window_seconds=float(getattr(args, "local_window", 2.0)),
        local_hop_seconds=float(getattr(args, "local_hop", 1.0)),
        include_global=bool(getattr(args, "include_global", True)),
    )
    config.validate()
    return config


def _machine_list(dataset: str, machine: str | None, all_machines: bool) -> list[str]:
    expected = list(DEVELOPMENT_MACHINES if dataset == "development" else EVALUATION_MACHINES)
    if all_machines:
        if machine is not None:
            raise ValueError("--machine and --all-machines cannot be combined")
        return expected
    if machine is None:
        raise ValueError("Select --machine or --all-machines")
    if machine not in expected:
        raise ValueError(f"Machine {machine!r} is not part of {dataset}")
    return [machine]


def _runtime(args: argparse.Namespace, download_checkpoint: bool = True) -> tuple[Any, Any, Any]:
    from asd_next_step.embedding_cache import EmbeddingCache
    from asd_next_step.panns_model import CheckpointManager, PannsEmbeddingExtractor

    dirs = output_dirs()
    manager = CheckpointManager(args.checkpoint)
    metadata = manager.ensure(download=download_checkpoint, resume=True)
    extractor = PannsEmbeddingExtractor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        amp=args.amp,
        download_if_missing=False,
    )
    cache = EmbeddingCache(dirs["embeddings"])
    return metadata, extractor, cache


def command_check_env(args: argparse.Namespace) -> int:
    from asd_next_step.environment import collect_environment, format_environment_report

    report = collect_environment(
        checkpoint_path=PANN_CHECKPOINT_PATH,
        verify_checkpoint=args.verify_checkpoint,
    )
    text = format_environment_report(report)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if getattr(args, "require_cuda", False) and not bool(
        report.get("torch", {}).get("cuda_available", False)
    ):
        raise RuntimeError(
            "CUDA was required but torch.cuda.is_available() is false. "
            "Install a CUDA-enabled PyTorch build and verify the NVIDIA driver before running."
        )
    return 0


def _extract_selected_records(
    index: pd.DataFrame,
    dataset: str,
    machine: str,
    extractor: Any,
    cache: Any,
    metadata: Any,
    audio_config: PannsAudioConfig,
    batch_size: int | str,
) -> None:
    from asd_next_step.dataset import select_records
    from asd_next_step.embeddings import extract_and_cache_records

    if dataset in {"development", "additional"}:
        train_key = dataset
        train = select_records(index, train_key, machine, "train")
        if train.empty:
            raise ValueError(f"No {dataset} train clips found for {machine}")
        extract_and_cache_records(
            train,
            dataset,
            machine,
            "train",
            extractor,
            cache,
            metadata,
            audio_config,
            batch_size,
        )
    if dataset in {"development", "evaluation"}:
        test = select_records(index, dataset, machine, "test")
        if test.empty:
            raise ValueError(f"No {dataset} test clips found for {machine}")
        extract_and_cache_records(
            test,
            dataset,
            machine,
            "test",
            extractor,
            cache,
            metadata,
            audio_config,
            batch_size,
        )


def command_extract(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset

    machines = _machine_list(args.dataset, args.machine, args.all_machines)
    index = indexed_dataset()
    metadata, extractor, cache = _runtime(args, args.download_checkpoint)
    audio_config = _audio_config(args)
    for machine in machines:
        _extract_selected_records(
            index,
            args.dataset,
            machine,
            extractor,
            cache,
            metadata,
            audio_config,
            args.batch_size,
        )
    print(f"Embedding extraction complete for {args.dataset}: {', '.join(machines)}")
    return 0


def _load_and_score_machine(
    index: pd.DataFrame,
    dataset: str,
    machine: str,
    config: BestConfig,
    extractor: Any,
    cache: Any,
    metadata: Any,
    audio_config: PannsAudioConfig,
    batch_size: int | str,
    max_train: int | None,
    max_test: int | None,
    save_artifacts: bool,
    search_cache: Any | None = None,
) -> Any:
    from asd_next_step.dataset import machine_train_test
    from asd_next_step.embeddings import load_machine_scales
    from asd_next_step.pipeline import score_machine

    train, test = machine_train_test(
        index,
        dataset,
        machine,
        max_train=max_train,
        max_test=max_test,
        seed=config.seed,
    )
    if search_cache is not None:
        return search_cache.score(
            train=train,
            test=test,
            dataset=dataset,
            machine=machine,
            config=config,
            extractor=extractor,
            cache=cache,
            metadata=metadata,
            audio_config=audio_config,
            batch_size=batch_size,
        )
    scales = load_machine_scales(
        train,
        test,
        dataset,
        machine,
        extractor,
        cache,
        metadata,
        audio_config,
        batch_size,
    )
    return score_machine(
        scales,
        config,
        dataset,
        machine,
        save_artifacts=save_artifacts,
    )


class _DevelopmentSearchScoreCache:
    """Reuse embeddings and structural scale scores across search candidates."""

    def __init__(self) -> None:
        self.embedding_scales: dict[tuple[str, str], Mapping[str, Any]] = {}
        self.scale_results: dict[tuple[object, ...], Any] = {}
        self.embedding_hits = 0
        self.embedding_misses = 0
        self.scale_hits = 0
        self.scale_misses = 0

    @staticmethod
    def _scale_key(
        dataset: str,
        machine: str,
        scale: str,
        config: BestConfig,
    ) -> tuple[object, ...]:
        calibration = config.calibration
        return (
            dataset,
            machine,
            scale,
            config.pca_dim,
            config.knn_k,
            config.local_top_k_ratio if scale == "local" else 1.0,
            config.seed,
            calibration.folds,
            calibration.shrinkage_strength,
            calibration.minimum_scale,
            calibration.threshold_quantile,
        )

    def score(
        self,
        *,
        train: pd.DataFrame,
        test: pd.DataFrame,
        dataset: str,
        machine: str,
        config: BestConfig,
        extractor: Any,
        cache: Any,
        metadata: Any,
        audio_config: PannsAudioConfig,
        batch_size: int | str,
    ) -> Any:
        from asd_next_step.embeddings import load_machine_scales
        from asd_next_step.pipeline import (
            combine_machine_scores,
            reweight_scale_result,
            score_scale,
        )

        embedding_key = (dataset, machine)
        if embedding_key not in self.embedding_scales:
            self.embedding_scales[embedding_key] = load_machine_scales(
                train,
                test,
                dataset,
                machine,
                extractor,
                cache,
                metadata,
                audio_config,
                batch_size,
            )
            self.embedding_misses += 1
        else:
            self.embedding_hits += 1
        scales = self.embedding_scales[embedding_key]
        needed = {
            "local": ("local",),
            "global": ("global",),
            "local_global": ("local", "global"),
        }[config.representation_mode]
        structural_results: dict[str, Any] = {}
        for scale in needed:
            key = self._scale_key(dataset, machine, scale, config)
            if key not in self.scale_results:
                self.scale_results[key] = score_scale(
                    scales[scale][0],
                    scales[scale][1],
                    config,
                    dataset,
                    machine,
                    save_artifacts=False,
                )
                self.scale_misses += 1
            else:
                self.scale_hits += 1
            structural_results[scale] = reweight_scale_result(
                self.scale_results[key], config.knn_ensemble_weight
            )
        combined = combine_machine_scores(structural_results, config)
        predictions = combined.predictions.copy()
        predictions["machine_type"] = machine
        return replace(combined, predictions=predictions)

    def statistics(self) -> dict[str, int]:
        return {
            "embedding_hits": self.embedding_hits,
            "embedding_misses": self.embedding_misses,
            "scale_score_hits": self.scale_hits,
            "scale_score_misses": self.scale_misses,
            "resident_machine_embedding_sets": len(self.embedding_scales),
            "resident_structural_scale_results": len(self.scale_results),
        }


def _metric_result(predictions: pd.DataFrame, score_col: str, expected: int) -> Any:
    from asd_next_step.official_metrics import compute_official_metrics

    return compute_official_metrics(
        predictions,
        score_col=score_col,
        machine_col="machine_type",
        section_col="section",
        domain_col="known_domain_if_training_or_development",
        label_col="label_if_available",
        expected_sections=expected,
    )


SEARCH_CONTEXT_SCHEMA_VERSION = 1


def _candidate_best_config(
    candidate: Mapping[str, object],
    seed: int,
    calibration: CalibrationConfig | None = None,
) -> BestConfig:
    return BestConfig(
        representation_mode=str(candidate["representation_mode"]),
        pca_dim=int(candidate["pca_dim"]),
        knn_k=int(candidate["knn_k"]),
        local_top_k_ratio=float(candidate["local_top_k_ratio"]),
        knn_ensemble_weight=float(candidate["knn_ensemble_weight"]),
        local_global_local_weight=float(candidate["local_global_local_weight"]),
        calibration=calibration or CalibrationConfig(),
        seed=seed,
    )


def _canonical_sha256(payload: object) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _source_tree_fingerprint() -> str:
    """Fingerprint scoring code so stale search metrics cannot cross revisions."""

    code_root = Path(__file__).resolve().parent / "asd_next_step"
    digest = hashlib.sha256()
    source_paths = [Path(__file__).resolve(), *sorted(code_root.glob("*.py"))]
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _dataset_index_fingerprint(index: pd.DataFrame) -> dict[str, object]:
    """Return a stable Development-index fingerprint including WAV file state."""

    if index.empty:
        return {"row_count": 0, "sha256": _canonical_sha256([])}
    selected = index.copy()
    if "dataset" in selected.columns:
        selected = selected[selected["dataset"] == "Development dataset"].copy()
    columns = [
        column
        for column in (
            "dataset",
            "machine_type",
            "split",
            "section",
            "domain",
            "label",
            "file_path",
            "clip_id",
        )
        if column in selected.columns
    ]
    records: list[dict[str, object]] = []
    for row in selected.loc[:, columns].fillna("").to_dict(orient="records"):
        record = {key: str(value) for key, value in row.items()}
        path_value = record.get("file_path")
        if path_value:
            path = Path(path_value)
            if path.is_file():
                stat = path.stat()
                record["file_size"] = int(stat.st_size)
                record["file_mtime_ns"] = int(stat.st_mtime_ns)
        records.append(record)
    records.sort(key=lambda item: tuple(str(item.get(column, "")) for column in columns))
    return {
        "row_count": len(records),
        "sha256": _canonical_sha256(records),
    }


def _audio_context(audio_config: object) -> Mapping[str, object]:
    if hasattr(audio_config, "__dataclass_fields__"):
        return asdict(audio_config)  # type: ignore[arg-type]
    if hasattr(audio_config, "__dict__"):
        return {
            str(key): value
            for key, value in sorted(vars(audio_config).items())
            if not str(key).startswith("_")
        }
    return {"type": type(audio_config).__qualname__}


def _checkpoint_context(metadata: object, checkpoint_path: Path) -> Mapping[str, object]:
    if metadata is not None and hasattr(metadata, "to_dict"):
        raw = metadata.to_dict()
        return {
            key: raw[key]
            for key in ("path", "url", "size", "md5", "sha256")
            if key in raw
        }
    result: dict[str, object] = {"path": str(checkpoint_path.resolve())}
    if checkpoint_path.is_file():
        stat = checkpoint_path.stat()
        result.update({"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    return result


def _runtime_context(args: argparse.Namespace) -> dict[str, object]:
    requested_device = str(args.device)
    if requested_device == "auto":
        try:
            import torch

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved_device = "unavailable"
    else:
        resolved_device = requested_device
    return {
        "batch_size": args.batch_size,
        "amp_requested": bool(args.amp),
        "amp_effective": bool(args.amp) and resolved_device.startswith("cuda"),
        "device_requested": requested_device,
        "device_resolved": resolved_device,
    }


def _build_search_context(
    *,
    index: pd.DataFrame,
    payload: Mapping[str, object],
    metadata: object,
    audio_config: object,
    args: argparse.Namespace,
    calibration: CalibrationConfig,
) -> dict[str, object]:
    details: dict[str, object] = {
        "schema_version": SEARCH_CONTEXT_SCHEMA_VERSION,
        "seed": int(args.seed),
        "yaml_config": payload,
        "calibration": asdict(calibration),
        "audio": _audio_context(audio_config),
        "checkpoint": _checkpoint_context(metadata, Path(args.checkpoint)),
        "runtime": _runtime_context(args),
        "subset": {
            "max_train": args.max_train,
            "max_test": args.max_test,
        },
        "development_index": _dataset_index_fingerprint(index),
        "source_tree_sha256": _source_tree_fingerprint(),
    }
    return {"search_context_id": _canonical_sha256(details), "details": details}


def _execution_provenance(
    metadata: object,
    audio_config: object,
    args: argparse.Namespace,
) -> dict[str, object]:
    details = {
        "checkpoint": _checkpoint_context(metadata, Path(args.checkpoint)),
        "audio": _audio_context(audio_config),
        "runtime": _runtime_context(args),
        "source_tree_sha256": _source_tree_fingerprint(),
    }
    return {
        "execution_context_id": _canonical_sha256(details),
        "details": details,
    }


def _archive_stale_search_progress(path: Path, context_ids: set[str]) -> Path:
    label = next(iter(sorted(context_ids)), "legacy")[:12] or "legacy"
    candidate = path.with_name(f"{path.stem}.stale_{label}{path.suffix}")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(
            f"{path.stem}.stale_{label}_{counter}{path.suffix}"
        )
        counter += 1
    path.replace(candidate)
    return candidate


def _write_search_progress(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def command_search(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset
    from asd_next_step.experiment_search import staged_global_search, write_search_outputs

    if args.max_train is not None or args.max_test is not None:
        raise ValueError(
            "Development search must use the complete train and test sets; "
            "use the smoke command for subset checks"
        )
    dirs = output_dirs()
    payload = load_yaml_config(args.config)
    space = search_space_from_mapping(payload)
    calibration = best_config_from_mapping(
        {"calibration": payload.get("calibration", {})}
    ).calibration
    audio_config = _audio_config(args)
    if not bool(getattr(audio_config, "include_global", True)) and any(
        mode in {"global", "local_global"} for mode in space.representation_mode
    ):
        raise ValueError(
            "Search space requests global embeddings but --no-include-global was selected"
        )
    index = indexed_dataset()
    metadata, extractor, cache = _runtime(args, download_checkpoint=True)
    search_context = _build_search_context(
        index=index,
        payload=payload,
        metadata=metadata,
        audio_config=audio_config,
        args=args,
        calibration=calibration,
    )
    context_id = str(search_context["search_context_id"])
    progress_path = dirs["configs"] / "development_search_progress.csv"
    if args.reset_search_progress and progress_path.exists():
        progress_path.unlink()
    rows: list[dict[str, object]] = (
        pd.read_csv(progress_path).to_dict(orient="records") if progress_path.exists() else []
    )
    if rows:
        existing_context_ids = {
            str(row.get("search_context_id", ""))
            for row in rows
            if pd.notna(row.get("search_context_id", ""))
        }
        if existing_context_ids != {context_id}:
            archive_path = _archive_stale_search_progress(
                progress_path, existing_context_ids
            )
            print(
                "Search context changed; archived stale progress at "
                f"{archive_path}"
            )
            rows = []
    write_json_atomic(
        dirs["configs"] / "development_search_context.json",
        search_context,
    )
    completed = {str(row["config_id"]): row for row in rows}
    search_score_cache = _DevelopmentSearchScoreCache()

    def evaluate(candidate: dict[str, object]) -> Mapping[str, float | int | str]:
        config_id = str(candidate["config_id"])
        if config_id in completed:
            cached = completed[config_id]
            return {
                key: cached[key]
                for key in ("official_omega", "mean_pauc", "worst_machine_component", "machine_count")
            }
        config = _candidate_best_config(candidate, args.seed, calibration)
        machine_predictions: list[pd.DataFrame] = []
        for machine in DEVELOPMENT_MACHINES:
            result = _load_and_score_machine(
                index,
                "development",
                machine,
                config,
                extractor,
                cache,
                metadata,
                audio_config,
                args.batch_size,
                args.max_train,
                args.max_test,
                save_artifacts=False,
                search_cache=search_score_cache,
            )
            machine_predictions.append(result.predictions)
        predictions = pd.concat(machine_predictions, ignore_index=True)
        official = _metric_result(predictions, "final_anomaly_score", len(DEVELOPMENT_MACHINES))
        metric_values = official.components[["source_auc", "target_auc", "pauc"]]
        result_metrics: dict[str, float | int | str] = {
            "official_omega": float(official.omega),
            "mean_pauc": float(official.components["pauc"].mean()),
            "worst_machine_component": float(metric_values.min(axis=1).min()),
            "machine_count": int(predictions["machine_type"].nunique()),
        }
        progress_row = (
            dict(candidate)
            | result_metrics
            | {"search_context_id": context_id}
        )
        rows.append(progress_row)
        completed[config_id] = progress_row
        _write_search_progress(progress_path, rows)
        print(json.dumps(progress_row, sort_keys=True))
        return result_metrics

    leaderboard, best = staged_global_search(space, evaluate)
    paths = write_search_outputs(
        leaderboard,
        best,
        space,
        dirs["configs"],
        dirs["metrics"],
        seed=args.seed,
        calibration=calibration,
        search_context=search_context,
    )
    from asd_next_step.plotting import plot_search_leaderboard

    plot_search_leaderboard(leaderboard, dirs["figures"] / "development_config_search_top10.png")
    write_json_atomic(
        dirs["metrics"] / "development_search_cache_statistics.json",
        search_score_cache.statistics(),
    )
    print(f"Best global config: {paths[1]}")
    print(json.dumps(best, indent=2, default=str))
    return 0


def _archived_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    from asd_next_step.official_metrics import compute_official_metrics

    project_root = Path(__file__).resolve().parents[1]
    experiments = {
        "Midterm fusion reconstruction": "fusion_mean_regularized",
        "Patch Log-Mel AE latent Mahalanobis": "patch_logmel_maha",
    }
    summary_rows: list[dict[str, object]] = []
    component_blocks: list[pd.DataFrame] = []
    for label, directory in experiments.items():
        prediction_dir = project_root / "outputs" / "experiments" / directory / "predictions"
        files = sorted(prediction_dir.glob("*_development_predictions.csv"))
        if len(files) != len(DEVELOPMENT_MACHINES):
            continue
        predictions = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        result = compute_official_metrics(
            predictions,
            score_col="normalized_mse",
            expected_sections=len(DEVELOPMENT_MACHINES),
        )
        components = result.components.copy()
        components.insert(0, "system", label)
        component_blocks.append(components)
        summary_rows.append({"system": label, "official_omega": result.omega})
    return pd.DataFrame(summary_rows), (
        pd.concat(component_blocks, ignore_index=True) if component_blocks else pd.DataFrame()
    )


def command_midterm_official(_args: argparse.Namespace) -> int:
    from asd_next_step.plotting import plot_system_comparison

    dirs = output_dirs()
    summary, components = _archived_baselines()
    if summary.empty or components.empty:
        raise FileNotFoundError("Complete archived Midterm prediction sets were not found")
    summary.to_csv(dirs["metrics"] / "midterm_official_baselines.csv", index=False)
    components.to_csv(
        dirs["metrics"] / "midterm_official_baseline_components.csv", index=False
    )
    plot_system_comparison(
        summary,
        dirs["figures"] / "midterm_official_baseline_comparison.png",
    )
    print(summary.to_string(index=False))
    return 0


def _write_development_outputs(
    predictions: pd.DataFrame,
    config: BestConfig,
    machine_results: Mapping[str, Any],
) -> dict[str, object]:
    from asd_next_step.plotting import (
        plot_backend_scatter,
        plot_machine_delta,
        plot_official_components,
        plot_score_distributions,
        plot_system_comparison,
    )

    dirs = output_dirs()
    systems = {
        "PANNs kNN": "knn_rank_score",
        "PANNs Mahalanobis": "maha_rank_score",
        "PANNs rank ensemble": "final_anomaly_score",
    }
    components: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for system, score_column in systems.items():
        result = _metric_result(predictions, score_column, len(DEVELOPMENT_MACHINES))
        block = result.components.copy()
        block.insert(0, "system", system)
        components.append(block)
        summary_rows.append(
            {
                "system": system,
                "official_omega": result.omega,
                "mean_source_auc": float(result.components["source_auc"].mean()),
                "mean_target_auc": float(result.components["target_auc"].mean()),
                "mean_pauc": float(result.components["pauc"].mean()),
            }
        )
    component_table = pd.concat(components, ignore_index=True)
    ensemble_components = component_table[component_table["system"] == "PANNs rank ensemble"].copy()
    ensemble_components.drop(columns="system").to_csv(
        dirs["metrics"] / "development_per_machine.csv", index=False
    )

    baseline_summary, baseline_components = _archived_baselines()
    if not baseline_summary.empty:
        summary_rows = baseline_summary.to_dict(orient="records") + summary_rows
    comparison = pd.DataFrame(summary_rows)
    comparison.to_csv(dirs["metrics"] / "development_system_comparison.csv", index=False)
    plot_system_comparison(
        comparison,
        dirs["figures"] / "development_system_comparison.png",
    )
    component_table.to_csv(dirs["metrics"] / "development_official_components.csv", index=False)

    ensemble_summary = next(row for row in summary_rows if row["system"] == "PANNs rank ensemble")
    payload: dict[str, object] = {
        "status": "complete",
        "best_config": asdict(config),
        "config_id": config.config_id,
        "systems": summary_rows,
        "official_omega": ensemble_summary["official_omega"],
        "thresholds": {machine: result.threshold for machine, result in machine_results.items()},
        "effective_pca_dims": {
            machine: result.effective_pca_dims for machine, result in machine_results.items()
        },
    }
    write_json_atomic(dirs["metrics"] / "development_summary.json", payload)
    plot_official_components(
        ensemble_components.drop(columns="system"),
        dirs["figures"] / "development_official_components.png",
    )
    plot_score_distributions(predictions, dirs["figures"] / "development_score_distributions.png")
    plot_backend_scatter(predictions, dirs["figures"] / "development_backend_scatter.png")
    if not baseline_components.empty:
        patch = baseline_components[
            baseline_components["system"] == "Patch Log-Mel AE latent Mahalanobis"
        ]
        plot_machine_delta(
            ensemble_components.drop(columns="system"),
            patch.drop(columns="system"),
            dirs["figures"] / "development_delta_vs_patch_logmel_maha.png",
        )
    return payload


def command_development(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset
    from asd_next_step.predictions import write_internal_predictions

    machines = _machine_list("development", args.machine, args.all_machines)
    config = load_best_config(args.best_config)
    audio_config = _audio_config(args)
    if config.representation_mode in {"global", "local_global"} and not audio_config.include_global:
        raise ValueError(
            f"Best config requires {config.representation_mode} embeddings; "
            "rerun with --include-global"
        )
    index = indexed_dataset()
    metadata, extractor, cache = _runtime(args, download_checkpoint=True)
    dirs = output_dirs()
    provenance = _execution_provenance(metadata, audio_config, args)
    subset_run = args.max_train is not None or args.max_test is not None
    results: dict[str, Any] = {}
    prediction_blocks: list[pd.DataFrame] = []
    for machine in machines:
        result = _load_and_score_machine(
            index,
            "development",
            machine,
            config,
            extractor,
            cache,
            metadata,
            audio_config,
            args.batch_size,
            args.max_train,
            args.max_test,
            save_artifacts=True,
        )
        results[machine] = result
        prediction_blocks.append(result.predictions)
        write_internal_predictions(
            result.predictions,
            dirs["predictions"]
            / "development"
            / f"{machine}{'_subset' if subset_run else ''}_predictions.csv",
        )
    predictions = pd.concat(prediction_blocks, ignore_index=True)
    if len(machines) == len(DEVELOPMENT_MACHINES) and not subset_run:
        summary = _write_development_outputs(predictions, config, results)
        summary["provenance"] = provenance
        write_json_atomic(dirs["metrics"] / "development_summary.json", summary)
        print(json.dumps(summary, indent=2, default=str))
    else:
        metric = _metric_result(predictions, "final_anomaly_score", len(machines))
        summary = {
            "status": "subset_only" if subset_run else "partial_machine_run",
            "machines": machines,
            "prediction_count": len(predictions),
            "official_omega_subset": metric.omega,
            "config_id": config.config_id,
            "max_train": args.max_train,
            "max_test": args.max_test,
            "provenance": provenance,
        }
        if subset_run:
            write_json_atomic(
                dirs["metrics"] / "development_subset_summary.json", summary
            )
        print(json.dumps(summary, indent=2))
    return 0


def command_smoke(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset
    from asd_next_step.embeddings import load_machine_scales
    from asd_next_step.dataset import machine_train_test
    from asd_next_step.pipeline import score_machine
    from asd_next_step.predictions import write_internal_predictions

    config = BestConfig(
        representation_mode="local_global" if args.include_global else "local",
        pca_dim=args.pca_dim,
        knn_k=args.knn_k,
        local_top_k_ratio=0.33,
        knn_ensemble_weight=0.5,
        local_global_local_weight=0.75,
        calibration=CalibrationConfig(),
        seed=42,
    )
    index = indexed_dataset()
    metadata, extractor, cache = _runtime(args, args.download_checkpoint)
    audio_config = _audio_config(args)
    train, test = machine_train_test(
        index,
        "development",
        args.machine,
        max_train=args.max_train,
        max_test=args.max_test,
        seed=config.seed,
    )
    scales = load_machine_scales(
        train,
        test,
        "development",
        args.machine,
        extractor,
        cache,
        metadata,
        audio_config,
        args.batch_size,
    )
    # A second load must be cache-only and verifies cache read/metadata/shape.
    cached_scales = load_machine_scales(
        train,
        test,
        "development",
        args.machine,
        extractor,
        cache,
        metadata,
        audio_config,
        args.batch_size,
    )
    for scale in scales:
        if scales[scale][0].vectors.shape != cached_scales[scale][0].vectors.shape:
            raise RuntimeError("Embedding cache round-trip changed a train embedding shape")
    result = score_machine(scales, config, "development", args.machine, save_artifacts=True)
    path = output_dirs()["predictions"] / "development" / f"{args.machine}_smoke_predictions.csv"
    write_internal_predictions(result.predictions, path)
    metric = _metric_result(result.predictions, "final_anomaly_score", 1)
    payload = {
        "status": "passed",
        "machine": args.machine,
        "train_clips": len(train),
        "test_clips": len(test),
        "local_embedding_shape": list(scales["local"][0].vectors.shape),
        "global_embedding_shape": (
            list(scales["global"][0].vectors.shape) if "global" in scales else None
        ),
        "effective_pca_dims": result.effective_pca_dims,
        "official_omega_subset": metric.omega,
        "prediction_csv": str(path),
    }
    smoke_path = output_dirs()["metrics"] / "panns_smoke.json"
    write_json_atomic(smoke_path, payload)
    print(json.dumps(payload, indent=2))
    return 0


def command_evaluation(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset
    from asd_next_step.predictions import (
        freeze_prediction_manifest,
        write_internal_predictions,
        write_official_files,
    )

    if not args.all_machines:
        raise ValueError("Evaluation prediction requires --all-machines")
    subset_run = args.max_train is not None or args.max_test is not None
    if args.write_official_files and subset_run:
        raise ValueError(
            "Official Evaluation files require the complete Additional Training and "
            "Evaluation sets; remove --max-train and --max-test"
        )
    config = load_best_config(args.best_config)
    audio_config = _audio_config(args)
    if config.representation_mode in {"global", "local_global"} and not audio_config.include_global:
        raise ValueError(
            f"Best config requires {config.representation_mode} embeddings; "
            "rerun with --include-global"
        )
    index = indexed_dataset()
    metadata, extractor, cache = _runtime(args, download_checkpoint=True)
    dirs = output_dirs()
    provenance = _execution_provenance(metadata, audio_config, args)
    blocks: list[pd.DataFrame] = []
    effective_dims: dict[str, object] = {}
    for machine in EVALUATION_MACHINES:
        result = _load_and_score_machine(
            index,
            "evaluation",
            machine,
            config,
            extractor,
            cache,
            metadata,
            audio_config,
            args.batch_size,
            args.max_train,
            args.max_test,
            save_artifacts=True,
        )
        blocks.append(result.predictions)
        effective_dims[machine] = result.effective_pca_dims
        write_internal_predictions(
            result.predictions,
            dirs["predictions"]
            / "evaluation"
            / f"{machine}{'_subset' if subset_run else ''}_predictions.csv",
        )
    predictions = pd.concat(blocks, ignore_index=True)
    official_paths: list[Path] = []
    frozen: dict[str, object] | None = None
    if args.write_official_files:
        submission_dir = dirs["official_submission"]
        existing = [
            path
            for path in [
                *submission_dir.glob("*.csv"),
                submission_dir / "prediction_manifest.json",
            ]
            if path.is_file()
        ]
        if existing:
            archive_dir = submission_dir / "archive" / str(time.time_ns())
            archive_dir.mkdir(parents=True, exist_ok=False)
            for path in existing:
                path.replace(archive_dir / path.name)
        official_paths = write_official_files(
            predictions,
            submission_dir,
            expected_files_per_machine=200,
        )
        frozen = freeze_prediction_manifest(
            official_paths,
            submission_dir / "prediction_manifest.json",
        )
        _verify_frozen_submission(submission_dir, require_complete=True)
    payload = {
        "status": "predictions_frozen" if frozen else "internal_predictions_complete",
        "best_config": asdict(config),
        "config_id": config.config_id,
        "machines": list(EVALUATION_MACHINES),
        "prediction_count": len(predictions),
        "official_file_count": len(official_paths),
        "effective_pca_dims": effective_dims,
        "prediction_manifest": frozen,
        "ground_truth_used": False,
        "provenance": provenance,
    }
    summary_name = "evaluation_subset_summary.json" if subset_run else "evaluation_summary.json"
    write_json_atomic(dirs["metrics"] / summary_name, payload)
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _expected_official_names() -> set[str]:
    names: set[str] = set()
    for machine in EVALUATION_MACHINES:
        names.add(f"anomaly_score_{machine}_section_00_test.csv")
        names.add(f"decision_result_{machine}_section_00_test.csv")
    return names


def _verify_frozen_submission(
    submission_dir: Path,
    *,
    require_complete: bool = True,
) -> tuple[list[Path], str, Mapping[str, object]]:
    from asd_next_step.predictions import sha256_file

    manifest_path = submission_dir / "prediction_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Predictions must be frozen before official evaluation")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Frozen prediction manifest is invalid: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("status") != "frozen":
        raise RuntimeError("Prediction manifest status must be 'frozen'")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Frozen prediction manifest contains no CSV files")

    verified_paths: list[Path] = []
    listed_names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise RuntimeError("Frozen prediction manifest contains an invalid entry")
        name = str(entry.get("name", ""))
        if not name or Path(name).name != name or not name.endswith(".csv"):
            raise RuntimeError(f"Unsafe filename in frozen prediction manifest: {name!r}")
        listed_names.append(name)
        path = submission_dir / name
        if not path.is_file():
            raise RuntimeError(f"Frozen prediction file is missing: {path}")
        expected_size = entry.get("size")
        if expected_size is not None and int(expected_size) != path.stat().st_size:
            raise RuntimeError(f"Frozen prediction size mismatch: {path}")
        if sha256_file(path) != str(entry.get("sha256", "")):
            raise RuntimeError(f"Frozen prediction hash mismatch: {path}")
        verified_paths.append(path)

    if len(listed_names) != len(set(listed_names)):
        raise RuntimeError("Frozen prediction manifest contains duplicate filenames")
    listed_set = set(listed_names)
    actual_set = {path.name for path in submission_dir.glob("*.csv") if path.is_file()}
    if actual_set != listed_set:
        unverified = sorted(actual_set - listed_set)
        missing = sorted(listed_set - actual_set)
        raise RuntimeError(
            "Submission CSV set does not match the frozen manifest; "
            f"unverified={unverified}, missing={missing}"
        )
    if require_complete and listed_set != _expected_official_names():
        raise RuntimeError(
            "Frozen manifest is not a complete 16-file Evaluation submission; "
            f"missing={sorted(_expected_official_names() - listed_set)}, "
            f"unexpected={sorted(listed_set - _expected_official_names())}"
        )
    manifest_sha256 = sha256_file(manifest_path)
    return sorted(verified_paths), manifest_sha256, manifest


def command_official_evaluator(args: argparse.Namespace) -> int:
    from asd_next_step.predictions import sha256_file


    evaluator_root = args.evaluator_root.resolve()
    evaluator_script = evaluator_root / "dcase2025_task2_evaluator.py"
    if not evaluator_script.is_file():
        raise FileNotFoundError(f"Official evaluator script not found: {evaluator_script}")
    verified_paths, manifest_sha256, _ = _verify_frozen_submission(
        args.submission_dir,
        require_complete=True,
    )

    dirs = output_dirs()
    run_id = f"{manifest_sha256[:16]}_{time.time_ns()}"
    evaluator_root_dir = dirs["root"] / "evaluator_input" / run_id
    evaluator_input = evaluator_root_dir / "DAT301m" / "panns_next_step"
    evaluator_input.mkdir(parents=True, exist_ok=True)
    for path in verified_paths:
        shutil.copy2(path, evaluator_input / path.name)
    result_dir = dirs["root"] / "evaluator_results" / run_id
    command = [
        sys.executable,
        str(evaluator_script),
        "--teams_root_dir",
        str(evaluator_root_dir.resolve()),
        "--result_dir",
        str(result_dir.resolve()),
        "--dir_depth",
        "2",
    ]
    completed = subprocess.run(command, cwd=evaluator_root, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Official evaluator exited with code {completed.returncode}")
    result_files = sorted(
        path for path in result_dir.rglob("*") if path.is_file() and path.stat().st_size > 0
    )
    if not result_files:
        raise RuntimeError(
            "Official evaluator returned success but produced no fresh result artifact"
        )
    summary = {
        "status": "complete",
        "prediction_manifest_sha256": manifest_sha256,
        "evaluator_root": str(evaluator_root),
        "evaluator_script_sha256": sha256_file(evaluator_script),
        "result_directory": str(result_dir),
        "result_files": [str(path) for path in result_files],
    }
    write_json_atomic(dirs["metrics"] / "official_evaluator_summary.json", summary)
    print(f"Official evaluator completed: {result_dir}")
    return 0


def _ensure_all_datasets(download_if_missing: bool, accept_license: bool, workers: int) -> None:
    from asd_next_step.config import DATASETS_ROOT, PROJECT_ROOT
    from asd_next_step.downloader import DCASEDownloader, validate_dataset_layout

    selected = ("development", "additional", "evaluation")
    validation = validate_dataset_layout(DATASETS_ROOT, selected)
    if validation.ok:
        return
    if not download_if_missing:
        validation.require_valid()
    with DCASEDownloader(
        root=DATASETS_ROOT,
        download_dir=PROJECT_ROOT / "downloads",
    ) as downloader:
        downloader.run(
            selected,
            accept_license=accept_license,
            resume=True,
            keep_archives=False,
            verify_only=False,
            workers=workers,
        )


def _read_json_mapping(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _search_outputs_valid(
    dirs: Mapping[str, Path],
    best_path: Path,
    search_context_id: str,
) -> bool:
    best_payload = _read_json_mapping(best_path)
    search_payload = _read_json_mapping(dirs["configs"] / "search_space.json")
    progress_path = dirs["configs"] / "development_search_progress.csv"
    leaderboard_path = dirs["metrics"] / "development_config_search.csv"
    if best_payload is None or search_payload is None:
        return False
    if best_payload.get("search_context_id") != search_context_id:
        return False
    context = search_payload.get("search_context")
    if not isinstance(context, dict) or context.get("search_context_id") != search_context_id:
        return False
    if not progress_path.is_file() or not leaderboard_path.is_file():
        return False
    try:
        config = load_best_config(best_path)
        progress = pd.read_csv(progress_path)
        leaderboard = pd.read_csv(leaderboard_path)
    except (OSError, ValueError, KeyError):
        return False
    if progress.empty or leaderboard.empty or "search_context_id" not in progress.columns:
        return False
    if set(progress["search_context_id"].astype(str)) != {search_context_id}:
        return False
    if "machine_count" not in leaderboard.columns:
        return False
    if not (leaderboard["machine_count"].astype(int) == len(DEVELOPMENT_MACHINES)).all():
        return False
    raw_best = best_payload.get("best_config")
    return bool(
        isinstance(raw_best, dict)
        and config.config_id == str(raw_best.get("config_id", ""))
    )


def _internal_prediction_set_valid(
    prediction_dir: Path,
    machines: Sequence[str],
    config_id: str,
    expected_per_machine: int,
) -> bool:
    from asd_next_step.predictions import validate_internal_predictions

    expected_names = {f"{machine}_predictions.csv" for machine in machines}
    actual_names = {
        path.name
        for path in prediction_dir.glob("*_predictions.csv")
        if path.is_file()
        and "_subset_" not in path.name
        and "_smoke_" not in path.name
    }
    if actual_names != expected_names:
        return False
    for machine in machines:
        path = prediction_dir / f"{machine}_predictions.csv"
        try:
            predictions = pd.read_csv(path, dtype={"section": str})
            validate_internal_predictions(predictions)
        except (OSError, ValueError, KeyError):
            return False
        if len(predictions) != expected_per_machine:
            return False
        if set(predictions["machine_type"].astype(str)) != {machine}:
            return False
        if set(predictions["config_id"].astype(str)) != {config_id}:
            return False
    return True


def _development_outputs_valid(
    dirs: Mapping[str, Path],
    config: BestConfig,
    execution_context_id: str,
) -> bool:
    summary = _read_json_mapping(dirs["metrics"] / "development_summary.json")
    if summary is None or summary.get("status") != "complete":
        return False
    if summary.get("config_id") != config.config_id:
        return False
    provenance = summary.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("execution_context_id") != execution_context_id:
        return False
    return _internal_prediction_set_valid(
        dirs["predictions"] / "development",
        DEVELOPMENT_MACHINES,
        config.config_id,
        expected_per_machine=200,
    )


def _evaluation_outputs_valid(
    dirs: Mapping[str, Path],
    config: BestConfig,
    execution_context_id: str,
) -> bool:
    summary = _read_json_mapping(dirs["metrics"] / "evaluation_summary.json")
    if summary is None or summary.get("status") != "predictions_frozen":
        return False
    if summary.get("config_id") != config.config_id:
        return False
    if int(summary.get("prediction_count", -1)) != 200 * len(EVALUATION_MACHINES):
        return False
    provenance = summary.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("execution_context_id") != execution_context_id:
        return False
    if not _internal_prediction_set_valid(
        dirs["predictions"] / "evaluation",
        EVALUATION_MACHINES,
        config.config_id,
        expected_per_machine=200,
    ):
        return False
    try:
        _verify_frozen_submission(dirs["official_submission"], require_complete=True)
    except (FileNotFoundError, RuntimeError, ValueError):
        return False
    return True


def _official_evaluator_outputs_valid(
    dirs: Mapping[str, Path],
    prediction_manifest_sha256: str,
    evaluator_root: Path,
) -> bool:
    from asd_next_step.predictions import sha256_file

    summary = _read_json_mapping(dirs["metrics"] / "official_evaluator_summary.json")
    if summary is None or summary.get("status") != "complete":
        return False
    if summary.get("prediction_manifest_sha256") != prediction_manifest_sha256:
        return False
    evaluator_script = evaluator_root.resolve() / "dcase2025_task2_evaluator.py"
    if not evaluator_script.is_file():
        return False
    if summary.get("evaluator_root") != str(evaluator_root.resolve()):
        return False
    if summary.get("evaluator_script_sha256") != sha256_file(evaluator_script):
        return False
    result_files = summary.get("result_files")
    return bool(
        isinstance(result_files, list)
        and result_files
        and all(Path(str(path)).is_file() for path in result_files)
    )


def _mark_stage_resumed(
    manifest: dict[str, Any],
    stage: str,
    manifest_path: Path,
) -> None:
    manifest.setdefault("stage_status", {})[stage] = "resumed"
    write_json_atomic(manifest_path, manifest)


def _refresh_manifest_environment(
    manifest: dict[str, Any],
    environment: Mapping[str, object],
) -> None:
    torch_status = environment.get("torch", {})
    if not isinstance(torch_status, Mapping):
        torch_status = {}
    manifest["environment"] = dict(environment)
    manifest["dataset"] = environment.get("dataset", {})
    manifest["torch_version"] = torch_status.get("version")
    manifest["cuda_version"] = torch_status.get("cuda_version")
    manifest["gpus"] = torch_status.get("gpus", [])


def command_run_all(args: argparse.Namespace) -> int:
    from asd_next_step.dataset import indexed_dataset
    from asd_next_step.environment import collect_environment
    from asd_next_step.manifest import new_manifest, timed_stage
    from asd_next_step.panns_model import CheckpointManager
    from asd_next_step.plotting import plot_runtime_cache_statistics

    dirs = output_dirs()
    manifest_path = dirs["root"] / "run_manifest.json"
    environment = collect_environment(checkpoint_path=args.checkpoint)
    existing_manifest = _read_json_mapping(manifest_path)
    if existing_manifest is not None and existing_manifest.get("schema_version") == 1:
        manifest: dict[str, Any] = dict(existing_manifest)
        manifest.setdefault("stage_status", {})
        manifest.setdefault("elapsed_seconds_by_stage", {})
    else:
        manifest = new_manifest(environment, seed=42)
    _refresh_manifest_environment(manifest, environment)
    write_json_atomic(manifest_path, manifest)

    with timed_stage(manifest, "dataset", manifest_path):
        _ensure_all_datasets(args.download_if_missing, args.accept_license, args.workers)
    environment = collect_environment(checkpoint_path=args.checkpoint)
    _refresh_manifest_environment(manifest, environment)
    write_json_atomic(manifest_path, manifest)

    with timed_stage(manifest, "checkpoint", manifest_path):
        metadata = CheckpointManager(args.checkpoint).ensure(download=True, resume=True)
        manifest["checkpoint"] = metadata.to_dict()

    search_args = argparse.Namespace(
        all_machines=True,
        config=args.config,
        metric="official_omega",
        seed=42,
        max_train=None,
        max_test=None,
        reset_search_progress=False,
        batch_size=args.batch_size,
        amp=args.amp,
        checkpoint=args.checkpoint,
        device=args.device,
        local_window=args.local_window,
        local_hop=args.local_hop,
        include_global=args.include_global,
    )
    payload = load_yaml_config(args.config)
    calibration = best_config_from_mapping(
        {"calibration": payload.get("calibration", {})}
    ).calibration
    audio_config = _audio_config(args)
    if not audio_config.include_global and any(
        mode in {"global", "local_global"}
        for mode in search_space_from_mapping(payload).representation_mode
    ):
        raise ValueError(
            "Search space requests global embeddings but --no-include-global was selected"
        )
    search_context = _build_search_context(
        index=indexed_dataset(),
        payload=payload,
        metadata=metadata,
        audio_config=audio_config,
        args=search_args,
        calibration=calibration,
    )
    search_context_id = str(search_context["search_context_id"])
    best_path = dirs["configs"] / "best_config.json"
    if _search_outputs_valid(dirs, best_path, search_context_id):
        _mark_stage_resumed(manifest, "development_search", manifest_path)
    else:
        with timed_stage(manifest, "development_search", manifest_path):
            command_search(search_args)

    config = load_best_config(best_path)
    execution_provenance = _execution_provenance(metadata, audio_config, args)
    execution_context_id = str(execution_provenance["execution_context_id"])
    manifest["best_config"] = asdict(config) | {"config_id": config.config_id}
    manifest["search_context_id"] = search_context_id
    manifest["execution_provenance"] = execution_provenance
    write_json_atomic(manifest_path, manifest)

    common = {
        "best_config": best_path,
        "max_train": None,
        "max_test": None,
        "batch_size": args.batch_size,
        "amp": args.amp,
        "checkpoint": args.checkpoint,
        "device": args.device,
        "local_window": args.local_window,
        "local_hop": args.local_hop,
        "include_global": args.include_global,
    }
    if _development_outputs_valid(dirs, config, execution_context_id):
        _mark_stage_resumed(manifest, "development_final", manifest_path)
    else:
        with timed_stage(manifest, "development_final", manifest_path):
            command_development(
                argparse.Namespace(all_machines=True, machine=None, **common)
            )

    if _evaluation_outputs_valid(dirs, config, execution_context_id):
        _mark_stage_resumed(manifest, "evaluation_prediction", manifest_path)
    else:
        with timed_stage(manifest, "evaluation_prediction", manifest_path):
            command_evaluation(
                argparse.Namespace(all_machines=True, write_official_files=True, **common)
            )

    if args.evaluator_root is not None:
        _, prediction_manifest_sha256, _ = _verify_frozen_submission(
            dirs["official_submission"], require_complete=True
        )
        if _official_evaluator_outputs_valid(
            dirs, prediction_manifest_sha256, args.evaluator_root
        ):
            _mark_stage_resumed(manifest, "official_evaluator", manifest_path)
        else:
            with timed_stage(manifest, "official_evaluator", manifest_path):
                command_official_evaluator(
                    argparse.Namespace(
                        evaluator_root=args.evaluator_root,
                        submission_dir=dirs["official_submission"],
                    )
                )
    else:
        manifest.setdefault("stage_status", {})["official_evaluator"] = "not_requested"

    elapsed = {
        str(stage): float(seconds)
        for stage, seconds in manifest.get("elapsed_seconds_by_stage", {}).items()
        if isinstance(seconds, (int, float))
    }
    if elapsed:
        plot_runtime_cache_statistics(
            elapsed,
            dirs["figures"] / "runtime_stage_statistics.png",
        )
    cache_files = [path for path in dirs["embeddings"].rglob("*") if path.is_file()]
    runtime_cache_summary = {
        "elapsed_seconds_by_stage": elapsed,
        "embedding_cache_file_count": len(cache_files),
        "embedding_cache_bytes": sum(path.stat().st_size for path in cache_files),
    }
    write_json_atomic(
        dirs["metrics"] / "runtime_cache_statistics.json",
        runtime_cache_summary,
    )
    final_summary = {
        "status": "complete",
        "best_config_id": config.config_id,
        "search_context_id": search_context_id,
        "execution_context_id": execution_context_id,
        "stage_status": manifest.get("stage_status", {}),
        "development_summary": str(dirs["metrics"] / "development_summary.json"),
        "evaluation_summary": str(dirs["metrics"] / "evaluation_summary.json"),
        "run_manifest": str(manifest_path),
    }
    write_json_atomic(dirs["metrics"] / "final_summary.json", final_summary)
    manifest["final_summary"] = final_summary
    write_json_atomic(manifest_path, manifest)
    print(f"Run complete: {manifest_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "check-env": command_check_env,
        "smoke": command_smoke,
        "extract-embeddings": command_extract,
        "search-development": command_search,
        "run-development": command_development,
        "run-evaluation": command_evaluation,
        "evaluate-official": command_official_evaluator,
        "report-midterm-official": command_midterm_official,
        "run-all": command_run_all,
    }
    try:
        return int(handlers[args.command](args))
    except KeyboardInterrupt:
        print("Interrupted; completed caches and stage outputs were preserved.", file=sys.stderr)
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Next-step command failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
