"""Global, staged Development configuration search.

Embedding extraction is intentionally outside this module. Callers provide an
evaluation callback backed by cached embeddings so every candidate is applied
to all seven machines without re-running PANNs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import (
    CalibrationConfig,
    DEVELOPMENT_MACHINES,
    SearchSpace,
    best_config_from_mapping,
    write_json_atomic,
)


Candidate = dict[str, object]
EvaluationCallback = Callable[[Candidate], Mapping[str, float | int | str]]


def candidate_id(candidate: Mapping[str, object]) -> str:
    payload = json.dumps(candidate, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def stage_a_candidates(space: SearchSpace) -> list[Candidate]:
    candidates: list[Candidate] = []
    for representation, pca_dim, knn_k, top_k in itertools.product(
        space.representation_mode,
        space.pca_dim,
        space.knn_k,
        space.local_top_k_ratio,
    ):
        candidate: Candidate = {
            "stage": "A",
            "representation_mode": representation,
            "pca_dim": int(pca_dim),
            "knn_k": int(knn_k),
            "local_top_k_ratio": float(top_k),
            "knn_ensemble_weight": float(space.stage_a_backend_weight),
            "local_global_local_weight": float(space.stage_a_local_weight),
        }
        candidate["config_id"] = candidate_id(candidate)
        candidates.append(candidate)
    return candidates


def stage_b_candidates(top_stage_a: pd.DataFrame, space: SearchSpace) -> list[Candidate]:
    candidates: dict[str, Candidate] = {}
    top = top_stage_a.head(space.stage_b_top_configs)
    for row in top.to_dict(orient="records"):
        local_weights: Iterable[float]
        if row["representation_mode"] == "local_global":
            local_weights = space.local_global_local_weight
        else:
            local_weights = (float(row["local_global_local_weight"]),)
        for backend_weight, local_weight in itertools.product(
            space.knn_ensemble_weight,
            local_weights,
        ):
            candidate = {
                "stage": "B",
                "parent_config_id": row["config_id"],
                "representation_mode": row["representation_mode"],
                "pca_dim": int(row["pca_dim"]),
                "knn_k": int(row["knn_k"]),
                "local_top_k_ratio": float(row["local_top_k_ratio"]),
                "knn_ensemble_weight": float(backend_weight),
                "local_global_local_weight": float(local_weight),
            }
            candidate["config_id"] = candidate_id(candidate)
            candidates[str(candidate["config_id"])] = candidate
    return list(candidates.values())


def _complexity_key(row: pd.Series) -> tuple[int, int, int]:
    representation_cost = {"global": 0, "local": 1, "local_global": 2}.get(
        str(row["representation_mode"]), 3
    )
    return representation_cost, int(row["pca_dim"]), int(row["knn_k"])


def rank_leaderboard(results: pd.DataFrame) -> pd.DataFrame:
    required = {
        "config_id",
        "official_omega",
        "mean_pauc",
        "worst_machine_component",
        "representation_mode",
        "pca_dim",
        "knn_k",
    }
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Search results are missing: {sorted(missing)}")
    ranked = results.copy()
    ranked["_repr_cost"] = ranked.apply(lambda row: _complexity_key(row)[0], axis=1)
    ranked = ranked.sort_values(
        [
            "official_omega",
            "mean_pauc",
            "worst_machine_component",
            "_repr_cost",
            "pca_dim",
            "knn_k",
            "config_id",
        ],
        ascending=[False, False, False, True, True, True, True],
        kind="mergesort",
    ).drop(columns="_repr_cost")
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1, dtype=int))
    return ranked.reset_index(drop=True)


def evaluate_candidates(
    candidates: Iterable[Candidate],
    evaluate: EvaluationCallback,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        metrics = dict(evaluate(candidate))
        if "official_omega" not in metrics:
            raise ValueError("Evaluation callback must return official_omega")
        row = dict(candidate)
        row.update(metrics)
        machine_count = int(row.get("machine_count", len(DEVELOPMENT_MACHINES)))
        if machine_count != len(DEVELOPMENT_MACHINES):
            raise ValueError(
                f"Configuration {candidate['config_id']} evaluated {machine_count} machines; "
                f"all {len(DEVELOPMENT_MACHINES)} are required"
            )
        rows.append(row)
    if not rows:
        raise ValueError("No candidate configurations were evaluated")
    return rank_leaderboard(pd.DataFrame(rows))


def staged_global_search(
    space: SearchSpace,
    evaluate: EvaluationCallback,
) -> tuple[pd.DataFrame, dict[str, object]]:
    stage_a = evaluate_candidates(stage_a_candidates(space), evaluate)
    stage_b = evaluate_candidates(stage_b_candidates(stage_a, space), evaluate)
    combined = pd.concat([stage_a, stage_b], ignore_index=True)
    combined = rank_leaderboard(combined.drop(columns="rank", errors="ignore"))
    best = combined.iloc[0].to_dict()
    return combined, best


def write_search_outputs(
    leaderboard: pd.DataFrame,
    best: Mapping[str, object],
    space: SearchSpace,
    config_dir: Path,
    metrics_dir: Path,
    seed: int = 42,
    calibration: CalibrationConfig | None = None,
    search_context: Mapping[str, object] | None = None,
) -> tuple[Path, Path, Path]:
    config_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    search_path = config_dir / "search_space.json"
    best_path = config_dir / "best_config.json"
    leaderboard_path = metrics_dir / "development_config_search.csv"
    search_payload: dict[str, object] = {
        "search_space": asdict(space),
        "seed": seed,
        "calibration": asdict(calibration or CalibrationConfig()),
    }
    if search_context is not None:
        search_payload["search_context"] = dict(search_context)
    write_json_atomic(search_path, search_payload)
    best_config = {
        key: best[key]
        for key in (
            "representation_mode",
            "pca_dim",
            "knn_k",
            "local_top_k_ratio",
            "knn_ensemble_weight",
            "local_global_local_weight",
            "config_id",
        )
        if key in best
    }
    best_config["seed"] = seed
    best_config["calibration"] = asdict(calibration or CalibrationConfig())
    search_candidate_id = str(best_config.pop("config_id"))
    # Candidate hashes intentionally include stage/parent search provenance.
    # The frozen config ID must instead be stable across search and final-run
    # serialization, so derive it from the complete semantic BestConfig.
    best_config["search_candidate_id"] = search_candidate_id
    best_config["config_id"] = best_config_from_mapping(best_config).config_id
    best_payload: dict[str, object] = {
        "selection_metric": "official_omega",
        "global_for_all_machines": True,
        "best_config": best_config,
        "development_metrics": {
            key: best[key]
            for key in ("official_omega", "mean_pauc", "worst_machine_component")
            if key in best
        },
    }
    if search_context is not None:
        best_payload["search_context_id"] = search_context.get("search_context_id")
    write_json_atomic(best_path, best_payload)
    leaderboard.to_csv(leaderboard_path, index=False)
    return search_path, best_path, leaderboard_path
