from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def reconstruction_scores(
    x: np.ndarray,
    x_hat: np.ndarray,
    mode: str = "mean",
    top_k_ratio: float = 0.1,
) -> np.ndarray:
    """Compute reconstruction-error anomaly scores.

    Modes:
        mean:      mean MSE over the whole tensor, the standard AE baseline.
        topk_time: average the largest per-frame reconstruction errors.
        mel_only:  use channel 0 only, useful for fusion ablations.
        mfcc_only: use channel 1 only, useful for fusion ablations.
    """

    if x.shape != x_hat.shape:
        raise ValueError(f"x and x_hat must have the same shape, got {x.shape} and {x_hat.shape}")

    err = np.square(x.astype(np.float32) - x_hat.astype(np.float32))

    if mode == "mean":
        return np.mean(err, axis=(1, 2, 3)).astype(np.float32)

    if mode == "topk_time":
        if not 0.0 < top_k_ratio <= 1.0:
            raise ValueError("top_k_ratio must be in (0, 1]")
        frame_error = np.mean(err, axis=(2, 3))
        k = max(1, int(np.ceil(frame_error.shape[1] * top_k_ratio)))
        topk = np.sort(frame_error, axis=1)[:, -k:]
        return np.mean(topk, axis=1).astype(np.float32)

    if mode == "mel_only":
        if err.shape[-1] < 1:
            raise ValueError("mel_only requires at least one channel")
        return np.mean(err[..., 0], axis=(1, 2)).astype(np.float32)

    if mode == "mfcc_only":
        if err.shape[-1] < 2:
            raise ValueError("mfcc_only requires fusion features with an MFCC channel")
        return np.mean(err[..., 1], axis=(1, 2)).astype(np.float32)

    raise ValueError(f"Unknown score mode: {mode}")


def normalize_scores(scores: np.ndarray, train_scores: np.ndarray) -> np.ndarray:
    return ((scores - float(np.mean(train_scores))) / (float(np.std(train_scores)) + 1e-8)).astype(np.float32)


def robust_normalize_scores(scores: np.ndarray, train_scores: np.ndarray) -> np.ndarray:
    median = float(np.median(train_scores))
    q75, q25 = np.percentile(train_scores, [75, 25])
    iqr = float(q75 - q25)
    return ((scores - median) / (iqr + 1e-8)).astype(np.float32)


def binary_labels(labels: list[str]) -> np.ndarray:
    mapping = {"normal": 0, "anomaly": 1}
    unknown = sorted(set(labels).difference(mapping))
    if unknown:
        raise ValueError(f"Unsupported labels for metric computation: {unknown}")
    return np.array([mapping[label] for label in labels], dtype=np.int32)


def auc_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y_true, scores)),
        "pauc_0_1": float(roc_auc_score(y_true, scores, max_fpr=0.1)),
    }


def roc_points(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return roc_curve(y_true, scores)


def harmonic_mean(values: list[float], eps: float = 1e-12) -> float:
    valid = np.array([v for v in values if np.isfinite(v)], dtype=np.float64)
    if valid.size == 0:
        return float("nan")
    return float(valid.size / np.sum(1.0 / np.maximum(valid, eps)))


def dcase_domain_metrics(predictions: pd.DataFrame, score_col: str) -> dict[str, float]:
    """Compute DCASE-style domain-aware metrics for one machine type.

    Development labels are available, so this function reports overall AUC,
    pAUC@0.1, AUC on source-domain test clips, AUC on target-domain test clips,
    and an omega-style harmonic mean. If a dataset split lacks anomaly clips for
    a domain, the function falls back to comparing that domain's normal clips
    against all anomaly clips so diagnostics can still be written.
    """

    if score_col not in predictions.columns:
        raise ValueError(f"Missing score column: {score_col}")

    y_true = binary_labels(predictions["label"].tolist())
    scores = predictions[score_col].to_numpy(dtype=np.float32)
    result = {
        "auc_overall": float(roc_auc_score(y_true, scores)),
        "pauc_0_1": float(roc_auc_score(y_true, scores, max_fpr=0.1)),
    }

    all_anomalies = predictions[predictions["label"] == "anomaly"]
    for domain in ("source", "target"):
        domain_df = predictions[predictions["domain"] == domain]
        key = f"auc_{domain}"

        if set(domain_df["label"]) >= {"normal", "anomaly"}:
            domain_y = binary_labels(domain_df["label"].tolist())
            domain_scores = domain_df[score_col].to_numpy(dtype=np.float32)
            result[key] = float(roc_auc_score(domain_y, domain_scores))
            continue

        normals = predictions[(predictions["label"] == "normal") & (predictions["domain"] == domain)]
        if normals.empty or all_anomalies.empty:
            result[key] = float("nan")
            continue

        fallback_y = np.concatenate([
            np.zeros(len(normals), dtype=np.int32),
            np.ones(len(all_anomalies), dtype=np.int32),
        ])
        fallback_scores = np.concatenate([
            normals[score_col].to_numpy(dtype=np.float32),
            all_anomalies[score_col].to_numpy(dtype=np.float32),
        ])
        result[key] = float(roc_auc_score(fallback_y, fallback_scores))

    result["omega_style"] = harmonic_mean([
        result.get("auc_source", float("nan")),
        result.get("auc_target", float("nan")),
        result["pauc_0_1"],
    ])
    return result


def score_summary(predictions: pd.DataFrame, score_col: str) -> pd.DataFrame:
    return (
        predictions.groupby(["domain", "label"], dropna=False)[score_col]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )
