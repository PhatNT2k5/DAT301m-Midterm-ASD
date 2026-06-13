from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from asd_baseline.config import AudioConfig, DATASETS_ROOT, DEVELOPMENT_MACHINES, OUTPUTS_ROOT, TrainConfig
from asd_baseline.dataset_index import build_index, summarize_index, validate_dcase_layout
from asd_baseline.features import FeatureNormalizer, extract_feature, extract_feature_batch
from asd_baseline.metrics import (
    auc_metrics,
    binary_labels,
    dcase_domain_metrics,
    normalize_scores,
    reconstruction_scores,
    roc_points,
    score_summary,
)


NORMALIZER_MODE = "per_bin"


def _ensure_output_dirs() -> dict[str, Path]:
    dirs = {
        "metrics": OUTPUTS_ROOT / "metrics",
        "figures": OUTPUTS_ROOT / "figures",
        "models": OUTPUTS_ROOT / "models",
        "predictions": OUTPUTS_ROOT / "predictions",
        "features": OUTPUTS_ROOT / "features",
        "run_configs": OUTPUTS_ROOT / "run_configs",
        "experiments": OUTPUTS_ROOT / "experiments",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _json_default(obj: Any) -> str:
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def validate_dataset() -> None:
    dirs = _ensure_output_dirs()
    index = build_index(DATASETS_ROOT)
    summary = summarize_index(index)
    index.to_csv(dirs["metrics"] / "dataset_index.csv", index=False)
    summary.to_csv(dirs["metrics"] / "dataset_summary.csv", index=False)
    errors = validate_dcase_layout(index)
    payload = {"status": "ok" if not errors else "failed", "errors": errors}
    (dirs["metrics"] / "dataset_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    if errors:
        raise SystemExit("Dataset validation failed:\n" + "\n".join(errors))
    print("Dataset validation passed.")


def _sample_train_records(df: pd.DataFrame, max_files: int | None, seed: int) -> pd.DataFrame:
    """Sample train records while preserving scarce target-domain normal clips.

    DCASE development training has many source normal clips but very few target
    normal clips. The previous random 160-file sample often left target clips out
    of the actual fit set. This function keeps all available target-normal files
    and samples source files only when a cap is requested.
    """

    df = df.sort_values("file_path").reset_index(drop=True)
    if max_files is None or len(df) <= max_files:
        return df

    if max_files <= 0:
        raise ValueError("max_train must be positive or None")

    target_df = df[df["domain"] == "target"]
    source_df = df[df["domain"] == "source"]
    other_df = df[~df["domain"].isin(["source", "target"])]

    keep_blocks: list[pd.DataFrame] = []
    remaining = max_files

    for block in (target_df, other_df):
        if block.empty:
            continue
        if len(block) <= remaining:
            keep_blocks.append(block)
            remaining -= len(block)
        else:
            keep_blocks.append(block.sample(n=remaining, random_state=seed))
            remaining = 0
            break

    if remaining > 0 and not source_df.empty:
        n_source = min(remaining, len(source_df))
        keep_blocks.append(source_df.sample(n=n_source, random_state=seed))

    sampled = pd.concat(keep_blocks, ignore_index=True)
    return sampled.sort_values("file_path").reset_index(drop=True)


def _sample_test_records(df: pd.DataFrame, max_files: int | None, seed: int) -> pd.DataFrame:
    """Optionally sample test data while keeping labels/domains as balanced as possible."""

    df = df.sort_values("file_path").reset_index(drop=True)
    if max_files is None or len(df) <= max_files:
        return df

    if max_files <= 0:
        raise ValueError("max_test must be positive or None")

    groups = list(df.groupby(["label", "domain"], dropna=False))
    if not groups:
        return df.sample(n=max_files, random_state=seed).sort_values("file_path").reset_index(drop=True)

    per_group = max(1, max_files // len(groups))
    pieces: list[pd.DataFrame] = []
    used = 0
    for _, group in groups:
        n = min(per_group, len(group), max_files - used)
        if n > 0:
            pieces.append(group.sample(n=n, random_state=seed))
            used += n
        if used >= max_files:
            break

    if used < max_files:
        used_paths = set(pd.concat(pieces)["file_path"]) if pieces else set()
        remaining_df = df[~df["file_path"].isin(used_paths)]
        extra = remaining_df.sample(n=max_files - used, random_state=seed)
        pieces.append(extra)

    return pd.concat(pieces, ignore_index=True).sort_values("file_path").reset_index(drop=True)


def _make_train_val_indices(train_df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("validation_split must be in (0, 1)")

    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(train_df))
    source_idx = np.flatnonzero(train_df["domain"].to_numpy() == "source")

    if len(source_idx) >= 2:
        val_size = max(1, int(round(len(source_idx) * val_ratio)))
        val_size = min(val_size, len(source_idx) - 1)
        val_idx = np.sort(rng.choice(source_idx, size=val_size, replace=False))
    else:
        val_size = max(1, int(round(len(all_idx) * val_ratio)))
        val_size = min(val_size, len(all_idx) - 1)
        val_idx = np.sort(rng.choice(all_idx, size=val_size, replace=False))

    fit_idx = np.setdiff1d(all_idx, val_idx)
    if fit_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Unable to create non-empty fit/validation split")
    return fit_idx, val_idx


def _paths_hash(paths: list[str]) -> str:
    payload = "\n".join(paths).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def _feature_cache_path(
    dirs: dict[str, Path],
    machine: str,
    split_name: str,
    paths: list[str],
    audio_cfg: AudioConfig,
) -> Path:
    cfg_payload = json.dumps(asdict(audio_cfg), sort_keys=True, default=_json_default)
    cfg_hash = hashlib.sha1(cfg_payload.encode("utf-8")).hexdigest()[:10]
    path_hash = _paths_hash(paths)
    machine_slug = machine.replace(" ", "_")
    return dirs["features"] / f"{machine_slug}_{split_name}_{len(paths)}_{cfg_hash}_{path_hash}.npz"


def _load_or_extract_features(
    df: pd.DataFrame,
    machine: str,
    split_name: str,
    audio_cfg: AudioConfig,
    dirs: dict[str, Path],
    use_cache: bool,
) -> np.ndarray:
    paths = df["file_path"].tolist()
    cache_path = _feature_cache_path(dirs, machine, split_name, paths, audio_cfg)

    if use_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_paths = data["paths"].astype(str).tolist()
            if cached_paths == paths:
                print(f"[{machine}] loaded cached {split_name} features: {cache_path.name}")
                return data["features"].astype(np.float32)

    print(f"[{machine}] extracting {split_name} features: {len(paths)} files")
    features = extract_feature_batch(paths, audio_cfg)
    if use_cache:
        np.savez_compressed(cache_path, features=features, paths=np.array(paths, dtype=str))
        print(f"[{machine}] cached {split_name} features: {cache_path.name}")
    return features


def _plot_loss(history: Any, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["loss"], label="train loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Autoencoder Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_scores(predictions: pd.DataFrame, score_col: str, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    for label, group in predictions.groupby("label"):
        plt.hist(group[score_col], bins=24, alpha=0.65, label=label)
    plt.xlabel(score_col)
    plt.ylabel("Clip count")
    plt.title(f"Development Test Score Distribution ({score_col})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_domain_scores(predictions: pd.DataFrame, score_col: str, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    groups = [
        ("source normal", (predictions["domain"] == "source") & (predictions["label"] == "normal")),
        ("target normal", (predictions["domain"] == "target") & (predictions["label"] == "normal")),
        ("anomaly", predictions["label"] == "anomaly"),
    ]
    for label, mask in groups:
        values = predictions.loc[mask, score_col]
        if not values.empty:
            plt.hist(values, bins=24, alpha=0.55, label=label)
    plt.xlabel(score_col)
    plt.ylabel("Clip count")
    plt.title(f"Domain-aware Score Distribution ({score_col})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_roc(y_true: np.ndarray, raw_scores: np.ndarray, norm_scores: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(5, 5))
    for label, scores in [("raw MSE", raw_scores), ("normalized MSE", norm_scores)]:
        fpr, tpr, _ = roc_points(y_true, scores)
        auc = auc_metrics(y_true, scores)["auc"]
        plt.plot(fpr, tpr, label=f"{label} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="0.6", label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _callbacks(train_cfg: TrainConfig):
    import tensorflow as tf

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=train_cfg.patience,
            min_delta=1e-4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=train_cfg.lr_patience,
            min_lr=train_cfg.min_learning_rate,
            verbose=1,
        ),
    ]


def _machine_slug(machine: str) -> str:
    return machine.replace(" ", "_")


def _safe_experiment_name(name: str) -> str:
    slug = re.sub(r'[<>:"/\\|?*\s]+', "_", name.strip())
    slug = slug.strip("._")
    if not slug:
        raise ValueError("experiment_name must contain at least one valid character")
    return slug


def _dedupe_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    dedupe_cols = [
        col
        for col in [
            "machine_type",
            "train_files",
            "test_files",
            "feature_mode",
            "score_mode",
            "model_variant",
            "peak_normalize",
            "mel_db_ref",
            "pad_mode",
        ]
        if col in metrics.columns
    ]
    return metrics.drop_duplicates(subset=dedupe_cols, keep="last")


def _write_experiment_metrics(
    dirs: dict[str, Path],
    new_metrics: pd.DataFrame,
    experiment_name: str | None,
    overwrite: bool,
) -> None:
    if not experiment_name:
        return

    experiment_slug = _safe_experiment_name(experiment_name)
    experiment_dir = dirs["experiments"] / experiment_slug
    experiment_dir.mkdir(parents=True, exist_ok=True)
    experiment_metrics_path = experiment_dir / "development_metrics.csv"

    if overwrite or not experiment_metrics_path.exists():
        experiment_metrics = new_metrics
    else:
        existing = pd.read_csv(experiment_metrics_path)
        experiment_metrics = _dedupe_metrics(pd.concat([existing, new_metrics], ignore_index=True))

    experiment_metrics.to_csv(experiment_metrics_path, index=False)
    print(f"Wrote experiment metrics {experiment_metrics_path}")


def _copy_if_exists(source: Path, destination_dir: Path) -> None:
    if source.exists():
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination_dir / source.name)


def _archive_experiment_artifacts(
    dirs: dict[str, Path],
    results: list[dict[str, float | int | str]],
    experiment_name: str | None,
) -> None:
    if not experiment_name:
        return

    experiment_slug = _safe_experiment_name(experiment_name)
    experiment_dir = dirs["experiments"] / experiment_slug

    for metric_name in ("dataset_summary.csv", "dataset_validation.json", "feature_smoke.json"):
        _copy_if_exists(dirs["metrics"] / metric_name, experiment_dir / "metrics")

    for result in results:
        machine = str(result["machine_type"])
        machine_slug = _machine_slug(machine)

        for metric_name in (
            f"{machine_slug}_metrics.csv",
            f"{machine_slug}_score_summary_raw.csv",
            f"{machine_slug}_score_summary_normalized.csv",
        ):
            _copy_if_exists(dirs["metrics"] / metric_name, experiment_dir / "metrics")

        for figure_path in dirs["figures"].glob(f"{machine_slug}_*.png"):
            _copy_if_exists(figure_path, experiment_dir / "figures")

        for model_name in (f"{machine_slug}_autoencoder.keras", f"{machine_slug}_normalizer.npz"):
            _copy_if_exists(dirs["models"] / model_name, experiment_dir / "models")

        _copy_if_exists(
            dirs["predictions"] / f"{machine_slug}_development_predictions.csv",
            experiment_dir / "predictions",
        )
        _copy_if_exists(dirs["run_configs"] / f"{machine_slug}_run_config.json", experiment_dir / "run_configs")

    print(f"Archived experiment artifacts under {experiment_dir}")


def run_machine(
    machine: str,
    index: pd.DataFrame,
    max_train: int | None,
    max_test: int | None,
    audio_cfg: AudioConfig,
    train_cfg: TrainConfig,
    score_mode: str,
    top_k_ratio: float,
    use_cache: bool,
) -> dict[str, float | int | str]:
    import tensorflow as tf
    from asd_baseline.model import build_autoencoder, set_reproducible

    dirs = _ensure_output_dirs()
    set_reproducible(train_cfg.seed)

    dev = index[index["dataset"] == "Development dataset"]
    train_df = dev[(dev["machine_type"] == machine) & (dev["split"] == "train") & (dev["label"] == "normal")]
    test_df = dev[(dev["machine_type"] == machine) & (dev["split"] == "test") & (dev["label"].isin(["normal", "anomaly"]))]
    if train_df.empty:
        raise ValueError(f"No development train records found for machine '{machine}'")
    if test_df.empty:
        raise ValueError(f"No development test records found for machine '{machine}'")

    train_df = _sample_train_records(train_df, max_train, train_cfg.seed)
    test_df = _sample_test_records(test_df, max_test, train_cfg.seed)
    fit_idx, val_idx = _make_train_val_indices(train_df, train_cfg.validation_split, train_cfg.seed)

    x_train_raw = _load_or_extract_features(train_df, machine, "train", audio_cfg, dirs, use_cache)
    normalizer = FeatureNormalizer.from_features(x_train_raw[fit_idx], mode=NORMALIZER_MODE)
    x_train = normalizer.transform(x_train_raw)

    x_test_raw = _load_or_extract_features(test_df, machine, "test", audio_cfg, dirs, use_cache)
    x_test = normalizer.transform(x_test_raw)

    x_fit = x_train[fit_idx]
    x_val = x_train[val_idx]

    model = build_autoencoder(
        input_shape=x_train.shape[1:],
        learning_rate=train_cfg.learning_rate,
        variant=train_cfg.model_variant,
        weight_decay=train_cfg.weight_decay,
        noise_std=train_cfg.noise_std,
    )

    print(
        f"[{machine}] training model input_shape={x_train.shape[1:]}, "
        f"fit={len(fit_idx)}, val={len(val_idx)}, score_mode={score_mode}"
    )
    history = model.fit(
        x_fit,
        x_fit,
        batch_size=train_cfg.batch_size,
        epochs=train_cfg.epochs,
        validation_data=(x_val, x_val),
        callbacks=_callbacks(train_cfg),
        verbose=2,
        shuffle=True,
    )

    train_hat = model.predict(x_train, batch_size=train_cfg.batch_size, verbose=0)
    test_hat = model.predict(x_test, batch_size=train_cfg.batch_size, verbose=0)

    train_scores = reconstruction_scores(x_train, train_hat, mode=score_mode, top_k_ratio=top_k_ratio)
    raw_scores = reconstruction_scores(x_test, test_hat, mode=score_mode, top_k_ratio=top_k_ratio)
    norm_scores = normalize_scores(raw_scores, train_scores)
    y_true = binary_labels(test_df["label"].tolist())

    predictions = test_df[["dataset", "machine_type", "section", "split", "domain", "label", "file_path"]].copy()
    predictions["raw_mse"] = raw_scores
    predictions["normalized_mse"] = norm_scores
    predictions["score_mode"] = score_mode
    predictions["feature_mode"] = audio_cfg.feature_mode
    predictions["model_variant"] = train_cfg.model_variant

    raw_metrics = auc_metrics(y_true, raw_scores)
    norm_metrics = auc_metrics(y_true, norm_scores)
    raw_domain_metrics = dcase_domain_metrics(predictions, "raw_mse")
    norm_domain_metrics = dcase_domain_metrics(predictions, "normalized_mse")

    target_train_count = int((train_df["domain"] == "target").sum())
    target_fit_count = int((train_df.iloc[fit_idx]["domain"] == "target").sum())

    result: dict[str, float | int | str] = {
        "machine_type": machine,
        "train_files": int(len(train_df)),
        "test_files": int(len(test_df)),
        "fit_files": int(len(fit_idx)),
        "val_files": int(len(val_idx)),
        "target_train_files": target_train_count,
        "target_fit_files": target_fit_count,
        "epochs_ran": int(len(history.history["loss"])),
        "feature_mode": audio_cfg.feature_mode,
        "score_mode": score_mode,
        "top_k_ratio": float(top_k_ratio),
        "model_variant": train_cfg.model_variant,
        "normalizer_mode": NORMALIZER_MODE,
        "peak_normalize": str(audio_cfg.peak_normalize),
        "mel_db_ref": audio_cfg.mel_db_ref,
        "pad_mode": audio_cfg.pad_mode,
        "train_score_mean": float(np.mean(train_scores)),
        "train_score_std": float(np.std(train_scores)),
        "raw_auc": raw_metrics["auc"],
        "raw_pauc_0_1": raw_metrics["pauc_0_1"],
        "norm_auc": norm_metrics["auc"],
        "norm_pauc_0_1": norm_metrics["pauc_0_1"],
        "raw_auc_source": raw_domain_metrics["auc_source"],
        "raw_auc_target": raw_domain_metrics["auc_target"],
        "raw_omega_style": raw_domain_metrics["omega_style"],
        "norm_auc_source": norm_domain_metrics["auc_source"],
        "norm_auc_target": norm_domain_metrics["auc_target"],
        "norm_omega_style": norm_domain_metrics["omega_style"],
    }

    machine_slug = _machine_slug(machine)
    model.save(dirs["models"] / f"{machine_slug}_autoencoder.keras", include_optimizer=False)
    normalizer.save(dirs["models"] / f"{machine_slug}_normalizer.npz")

    run_config = {
        "machine_type": machine,
        "audio_config": asdict(audio_cfg),
        "train_config": asdict(train_cfg),
        "score_mode": score_mode,
        "top_k_ratio": top_k_ratio,
        "normalizer_mode": NORMALIZER_MODE,
        "max_train": max_train,
        "max_test": max_test,
        "use_cache": use_cache,
    }
    (dirs["run_configs"] / f"{machine_slug}_run_config.json").write_text(
        json.dumps(run_config, indent=2, default=_json_default),
        encoding="utf-8",
    )

    predictions.to_csv(dirs["predictions"] / f"{machine_slug}_development_predictions.csv", index=False)
    score_summary(predictions, "raw_mse").to_csv(dirs["metrics"] / f"{machine_slug}_score_summary_raw.csv", index=False)
    score_summary(predictions, "normalized_mse").to_csv(dirs["metrics"] / f"{machine_slug}_score_summary_normalized.csv", index=False)

    _plot_loss(history, dirs["figures"] / f"{machine_slug}_loss_curve.png")
    _plot_scores(predictions, "raw_mse", dirs["figures"] / f"{machine_slug}_score_distribution_raw.png")
    _plot_scores(predictions, "normalized_mse", dirs["figures"] / f"{machine_slug}_score_distribution_normalized.png")
    _plot_domain_scores(predictions, "raw_mse", dirs["figures"] / f"{machine_slug}_score_distribution_domain_raw.png")
    _plot_roc(y_true, raw_scores, norm_scores, dirs["figures"] / f"{machine_slug}_roc.png")

    pd.DataFrame([result]).to_csv(dirs["metrics"] / f"{machine_slug}_metrics.csv", index=False)
    print(json.dumps(result, indent=2))
    return result


def run_development(args: argparse.Namespace) -> None:
    dirs = _ensure_output_dirs()
    index = build_index(DATASETS_ROOT)
    machines = args.machines if args.machines else [args.machine]

    audio_cfg = AudioConfig(
        target_seconds=args.target_seconds,
        target_frames=args.target_frames,
        feature_mode=args.feature_mode,
        peak_normalize=args.peak_normalize,
        trim_silence=args.trim_silence,
        trim_top_db=args.trim_top_db,
        mel_db_ref=args.mel_db_ref,
        pad_mode=args.pad_mode,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=args.validation_split,
        learning_rate=args.learning_rate,
        seed=args.seed,
        patience=args.patience,
        lr_patience=args.lr_patience,
        min_learning_rate=args.min_learning_rate,
        model_variant=args.model_variant,
        weight_decay=args.weight_decay,
        noise_std=args.noise_std,
    )

    results = [
        run_machine(
            machine=machine,
            index=index,
            max_train=args.max_train,
            max_test=args.max_test,
            audio_cfg=audio_cfg,
            train_cfg=train_cfg,
            score_mode=args.score_mode,
            top_k_ratio=args.top_k_ratio,
            use_cache=not args.no_cache,
        )
        for machine in machines
    ]

    metrics_path = dirs["metrics"] / "development_metrics.csv"
    new_metrics = pd.DataFrame(results)
    if args.overwrite_metrics or not metrics_path.exists():
        combined = new_metrics
    else:
        existing = pd.read_csv(metrics_path)
        combined = _dedupe_metrics(pd.concat([existing, new_metrics], ignore_index=True))
    combined.to_csv(metrics_path, index=False)
    print(f"Wrote {metrics_path}")
    _write_experiment_metrics(dirs, new_metrics, args.experiment_name, args.overwrite_metrics)
    _archive_experiment_artifacts(dirs, results, args.experiment_name)


def smoke_feature(args: argparse.Namespace) -> None:
    dirs = _ensure_output_dirs()
    index = build_index(DATASETS_ROOT)
    row = index[(index["dataset"] == "Development dataset") & (index["machine_type"] == args.machine) & (index["split"] == "train")].iloc[0]
    cfg = AudioConfig(
        target_seconds=args.target_seconds,
        target_frames=args.target_frames,
        feature_mode=args.feature_mode,
        peak_normalize=args.peak_normalize,
        trim_silence=args.trim_silence,
        trim_top_db=args.trim_top_db,
        mel_db_ref=args.mel_db_ref,
        pad_mode=args.pad_mode,
    )
    feature = extract_feature(row["file_path"], cfg)
    payload = {
        "file": row["file_path"],
        "audio_config": asdict(cfg),
        "shape": list(feature.shape),
        "dtype": str(feature.dtype),
        "min": float(np.min(feature)),
        "max": float(np.max(feature)),
        "mean": float(np.mean(feature)),
        "std": float(np.std(feature)),
    }
    (dirs["metrics"] / "feature_smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _add_common_feature_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-seconds", type=float, default=10.0)
    parser.add_argument("--target-frames", type=int, default=320)
    parser.add_argument("--feature-mode", choices=["fusion", "logmel", "mfcc"], default="fusion")
    parser.add_argument("--peak-normalize", action="store_true", help="Reproduce peak amplitude normalization as an ablation")
    parser.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence before fixed-length crop/pad")
    parser.add_argument("--trim-top-db", type=int, default=30)
    parser.add_argument("--mel-db-ref", choices=["constant", "max"], default="constant")
    parser.add_argument("--pad-mode", choices=["edge", "min", "constant"], default="edge")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DCASE 2025 Task 2 optimized ASD baseline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Validate local DCASE directory structure")

    smoke = sub.add_parser("smoke-feature", help="Extract one feature tensor for a quick shape check")
    smoke.add_argument("--machine", default="fan")
    _add_common_feature_args(smoke)

    run = sub.add_parser("run-development", help="Train/evaluate on development dataset")
    run.add_argument("--machine", default="fan")
    run.add_argument("--machines", nargs="*", default=None, choices=list(DEVELOPMENT_MACHINES))
    run.add_argument(
        "--all-development-machines",
        action="store_true",
        help="Shortcut for all 7 development machines.",
    )
    run.add_argument("--max-train", type=int, default=None, help="Default None uses all normal training files")
    run.add_argument("--max-test", type=int, default=None, help="Default None uses all development test files")
    run.add_argument("--epochs", type=int, default=60)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--learning-rate", type=float, default=1e-3)
    run.add_argument("--validation-split", type=float, default=0.1)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--patience", type=int, default=8)
    run.add_argument("--lr-patience", type=int, default=3)
    run.add_argument("--min-learning-rate", type=float, default=1e-5)
    run.add_argument("--weight-decay", type=float, default=1e-5)
    run.add_argument("--noise-std", type=float, default=0.03)
    run.add_argument("--model-variant", choices=["regularized", "lite"], default="regularized")
    run.add_argument("--score-mode", choices=["mean", "topk_time", "mel_only", "mfcc_only"], default="mean")
    run.add_argument("--top-k-ratio", type=float, default=0.1)
    run.add_argument("--no-cache", action="store_true", help="Disable feature caching")
    run.add_argument("--overwrite-metrics", action="store_true", help="Replace development_metrics.csv instead of appending")
    run.add_argument(
        "--experiment-name",
        default=None,
        help=(
            "Also archive this command's metrics, figures, models, predictions, and run configs "
            "under outputs/experiments/<name>/ for comparisons."
        ),
    )
    _add_common_feature_args(run)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "validate":
        validate_dataset()
    elif args.command == "smoke-feature":
        smoke_feature(args)
    elif args.command == "run-development":
        if getattr(args, "all_development_machines", False):
            args.machines = list(DEVELOPMENT_MACHINES)
        run_development(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
