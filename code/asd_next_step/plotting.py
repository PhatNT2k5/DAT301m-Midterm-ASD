"""Diagnostic figures for the next-step pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_official_components(components: pd.DataFrame, path: Path) -> Path:
    required = {"machine_type", "source_auc", "target_auc", "pauc"}
    missing = required.difference(components.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    table = components.groupby("machine_type", sort=True)[["source_auc", "target_auc", "pauc"]].mean()
    ax = table.plot(kind="bar", figsize=(10, 5), ylim=(0.0, 1.0))
    ax.set_ylabel("Metric")
    ax.set_title("DCASE Development Official Components")
    ax.legend(["Source AUC", "Target AUC", "pAUC"], loc="lower right")
    ax.figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=180)
    _pyplot().close(ax.figure)
    return path


def plot_score_distributions(predictions: pd.DataFrame, path: Path) -> Path:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 5))
    groups = (
        ("source normal", (predictions["label_if_available"] == "normal") & (predictions["known_domain_if_training_or_development"] == "source")),
        ("target normal", (predictions["label_if_available"] == "normal") & (predictions["known_domain_if_training_or_development"] == "target")),
        ("anomaly", predictions["label_if_available"] == "anomaly"),
    )
    for label, mask in groups:
        values = predictions.loc[mask, "final_anomaly_score"].to_numpy(dtype=float)
        if values.size:
            ax.hist(values, bins=30, alpha=0.55, density=True, label=label)
    ax.set_xlabel("Final anomaly score")
    ax.set_ylabel("Density")
    ax.set_title("Development Score Distributions")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_backend_scatter(predictions: pd.DataFrame, path: Path) -> Path:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6, 6))
    labels = predictions.get("label_if_available", pd.Series("unknown", index=predictions.index))
    for label in sorted(labels.unique()):
        mask = labels == label
        ax.scatter(
            predictions.loc[mask, "knn_rank_score"],
            predictions.loc[mask, "maha_rank_score"],
            s=18,
            alpha=0.65,
            label=str(label),
        )
    ax.set_xlabel("kNN OOF-rank score")
    ax.set_ylabel("Mahalanobis OOF-rank score")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Backend Rank Agreement")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_search_leaderboard(leaderboard: pd.DataFrame, path: Path, top_n: int = 10) -> Path:
    if "official_omega" not in leaderboard.columns:
        raise ValueError("Leaderboard requires official_omega")
    plot_data = leaderboard.sort_values("official_omega", ascending=False).head(top_n).copy()
    labels = plot_data.get("config_id", plot_data.index.astype(str)).astype(str)
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(plot_data))
    ax.bar(positions, plot_data["official_omega"].to_numpy(dtype=float))
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Official Development Omega")
    ax.set_title(f"Top {len(plot_data)} Global Configurations")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_machine_delta(
    panns_components: pd.DataFrame,
    baseline_components: pd.DataFrame,
    path: Path,
) -> Path:
    columns = ["source_auc", "target_auc", "pauc"]
    panns = panns_components.groupby("machine_type")[columns].mean().mean(axis=1)
    baseline = baseline_components.groupby("machine_type")[columns].mean().mean(axis=1)
    delta = panns.subtract(baseline, fill_value=np.nan).dropna().sort_index()
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#2b8cbe" if value >= 0 else "#d7301f" for value in delta]
    ax.bar(delta.index, delta.values, color=colors)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Mean component delta")
    ax.set_title("PANNs Ensemble vs Midterm Extension")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_runtime_cache_statistics(statistics: Mapping[str, float], path: Path) -> Path:
    plt = _pyplot()
    labels = list(statistics)
    values = [float(statistics[label]) for label in labels]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values)
    ax.set_ylabel("Seconds")
    ax.set_title("Runtime and Cache Statistics")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_system_comparison(comparison: pd.DataFrame, path: Path) -> Path:
    required = {"system", "official_omega"}
    missing = required.difference(comparison.columns)
    if missing:
        raise ValueError(f"Missing comparison columns: {sorted(missing)}")
    data = comparison.dropna(subset=["official_omega"]).copy()
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(data))
    ax.bar(positions, data["official_omega"].to_numpy(dtype=float))
    ax.set_xticks(positions, data["system"].astype(str), rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Official Omega")
    ax.set_title("Development System Comparison")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
