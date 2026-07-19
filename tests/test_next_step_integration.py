from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from asd_next_step.config import (  # noqa: E402
    BestConfig,
    CalibrationConfig,
    SearchSpace,
    load_best_config,
)
from asd_next_step.embeddings import ScaleEmbeddings  # noqa: E402
from asd_next_step.experiment_search import (  # noqa: E402
    rank_leaderboard,
    staged_global_search,
    write_search_outputs,
)
from asd_next_step.manifest import new_manifest, timed_stage  # noqa: E402
from asd_next_step.pipeline import (  # noqa: E402
    MachineScoreResult,
    combine_machine_scores,
    reweight_scale_result,
    score_machine,
)
from asd_next_step.predictions import (  # noqa: E402
    INTERNAL_PREDICTION_COLUMNS,
    SCORE_COLUMNS,
    freeze_prediction_manifest,
    write_internal_predictions,
    write_official_files,
)
import run_panns_next_step as next_step_cli  # noqa: E402


def _clip_specs(split: str) -> list[tuple[str, str, str]]:
    if split == "train":
        return [
            (f"train_{domain}_{index:02d}", domain, "normal")
            for domain in ("source", "target")
            for index in range(6)
        ]
    if split == "test":
        return [
            (f"test_{domain}_{label}_{index:02d}", domain, label)
            for domain in ("source", "target")
            for label in ("normal", "anomaly")
            for index in range(2)
        ]
    raise ValueError(f"Unknown split: {split}")


def _base_vector(domain: str, label: str, dimension: int) -> np.ndarray:
    vector = np.zeros(dimension, dtype=np.float32)
    if label == "anomaly":
        vector[2] = 1.0
        vector[3] = 0.20 if domain == "source" else -0.20
    else:
        vector[0] = 1.0 if domain == "source" else -1.0
        vector[1] = 0.15
    return vector


def _synthetic_scale(split: str, scale: str, *, reverse: bool = False) -> ScaleEmbeddings:
    specs = _clip_specs(split)
    if reverse:
        specs = list(reversed(specs))
    dimension = 12
    segments_per_clip = 3 if scale == "local" else 1
    seed = 1_000 + (0 if split == "train" else 100) + (0 if scale == "local" else 10)
    rng = np.random.default_rng(seed)

    vectors: list[np.ndarray] = []
    clip_ids: list[str] = []
    domains: list[str] = []
    sections: list[str] = []
    file_paths: list[str] = []
    file_names: list[str] = []
    labels: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for clip_id, domain, label in specs:
        clip_center = _base_vector(domain, label, dimension)
        clip_center = clip_center + rng.normal(0.0, 0.025, size=dimension)
        for segment_index in range(segments_per_clip):
            vectors.append(
                (clip_center + rng.normal(0.0, 0.008, size=dimension)).astype(np.float32)
            )
            clip_ids.append(clip_id)
            domains.append(domain)
            sections.append("00")
            file_name = f"section_00_{clip_id}.wav"
            file_names.append(file_name)
            file_paths.append(f"/synthetic/fan/{split}/{file_name}")
            labels.append(label)
            starts.append(float(segment_index))
            ends.append(float(segment_index + 2))

    return ScaleEmbeddings(
        vectors=np.asarray(vectors, dtype=np.float32),
        clip_ids=np.asarray(clip_ids, dtype=str),
        domains=np.asarray(domains, dtype=str),
        sections=np.asarray(sections, dtype=str),
        file_paths=np.asarray(file_paths, dtype=str),
        file_names=np.asarray(file_names, dtype=str),
        labels=np.asarray(labels, dtype=str),
        segment_starts=np.asarray(starts, dtype=np.float32),
        segment_ends=np.asarray(ends, dtype=np.float32),
        scale=scale,
    )


@pytest.fixture(scope="module")
def synthetic_machine_result() -> MachineScoreResult:
    config = BestConfig(
        representation_mode="local_global",
        pca_dim=5,
        knn_k=2,
        local_top_k_ratio=0.50,
        knn_ensemble_weight=0.60,
        local_global_local_weight=0.65,
        calibration=CalibrationConfig(
            folds=3,
            shrinkage_strength=2.0,
            minimum_scale=1e-6,
            threshold_quantile=0.90,
        ),
        seed=19,
    )
    return score_machine(
        {
            "local": (
                _synthetic_scale("train", "local"),
                _synthetic_scale("test", "local"),
            ),
            "global": (
                _synthetic_scale("train", "global", reverse=True),
                _synthetic_scale("test", "global", reverse=True),
            ),
        },
        config,
        dataset_key="synthetic_development",
        machine="fan",
    )


def test_score_machine_local_global_end_to_end(
    synthetic_machine_result: MachineScoreResult,
) -> None:
    result = synthetic_machine_result
    predictions = result.predictions

    assert len(predictions) == 8
    assert tuple(predictions.columns) == INTERNAL_PREDICTION_COLUMNS
    assert set(predictions["machine_type"]) == {"fan"}
    assert set(predictions["known_domain_if_training_or_development"]) == {
        "source",
        "target",
    }
    assert set(predictions["label_if_available"]) == {"normal", "anomaly"}
    assert set(result.scale_results) == {"local", "global"}
    assert result.effective_pca_dims == {"local": 5, "global": 5}
    assert result.oof_final_scores.shape == (12,)
    assert np.isfinite(result.threshold)
    assert np.all(np.isfinite(predictions.loc[:, SCORE_COLUMNS].to_numpy(dtype=float)))

    for column in ("knn_rank_score", "maha_rank_score", "final_anomaly_score"):
        assert predictions[column].between(0.0, 1.0).all()
    assert (predictions["local_score"] > 0.0).any()
    assert (predictions["global_score"] > 0.0).any()
    assert predictions["config_id"].nunique() == 1

    grouped = predictions.groupby("label_if_available")["final_anomaly_score"].mean()
    assert grouped["anomaly"] > grouped["normal"]


def test_cached_scale_reweight_matches_fresh_score_machine(
    synthetic_machine_result: MachineScoreResult,
) -> None:
    new_config = BestConfig(
        representation_mode="local_global",
        pca_dim=5,
        knn_k=2,
        local_top_k_ratio=0.50,
        knn_ensemble_weight=0.25,
        local_global_local_weight=0.80,
        calibration=CalibrationConfig(
            folds=3,
            shrinkage_strength=2.0,
            minimum_scale=1e-6,
            threshold_quantile=0.90,
        ),
        seed=19,
    )
    reweighted_scales = {
        scale: reweight_scale_result(result, new_config.knn_ensemble_weight)
        for scale, result in synthetic_machine_result.scale_results.items()
    }
    cached_combined = combine_machine_scores(reweighted_scales, new_config)
    fresh = score_machine(
        {
            "local": (
                _synthetic_scale("train", "local"),
                _synthetic_scale("test", "local"),
            ),
            "global": (
                _synthetic_scale("train", "global", reverse=True),
                _synthetic_scale("test", "global", reverse=True),
            ),
        },
        new_config,
        dataset_key="synthetic_development",
        machine="fan",
    )

    for scale, reweighted in reweighted_scales.items():
        original = synthetic_machine_result.scale_results[scale]
        assert reweighted.knn is original.knn
        assert reweighted.mahalanobis is original.mahalanobis
        assert reweighted.clip_ids is original.clip_ids
        np.testing.assert_allclose(
            reweighted.ensemble_score,
            fresh.scale_results[scale].ensemble_score,
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            reweighted.oof_ensemble_score,
            fresh.scale_results[scale].oof_ensemble_score,
            rtol=0.0,
            atol=1e-7,
        )

    cached_predictions = cached_combined.predictions.assign(machine_type="fan")
    pd.testing.assert_frame_equal(
        cached_predictions,
        fresh.predictions,
        check_exact=False,
        rtol=0.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        cached_combined.oof_final_scores,
        fresh.oof_final_scores,
        rtol=0.0,
        atol=1e-7,
    )
    assert cached_combined.threshold == pytest.approx(fresh.threshold, abs=1e-7)


@pytest.mark.parametrize("weight", [0.0, -0.1, 1.1, np.nan, np.inf, True, "invalid"])
def test_reweight_scale_result_rejects_invalid_weight(
    synthetic_machine_result: MachineScoreResult,
    weight: object,
) -> None:
    with pytest.raises(ValueError, match="knn_ensemble_weight"):
        reweight_scale_result(synthetic_machine_result.scale_results["local"], weight)


def test_score_machine_rejects_anomaly_labeled_training_embeddings() -> None:
    train = _synthetic_scale("train", "local")
    labels = train.labels.copy()
    labels[0] = "anomaly"
    tainted_train = replace(train, labels=labels)
    config = BestConfig(
        representation_mode="local",
        pca_dim=4,
        knn_k=1,
        calibration=CalibrationConfig(folds=3),
        seed=23,
    )

    with pytest.raises(ValueError, match="anomaly"):
        score_machine(
            {"local": (tainted_train, _synthetic_scale("test", "local"))},
            config,
            dataset_key="synthetic_development",
            machine="fan",
        )


@pytest.mark.parametrize("representation_mode", ["global", "local_global"])
def test_score_machine_reports_when_global_embeddings_are_unavailable(
    representation_mode: str,
) -> None:
    local_train = _synthetic_scale("train", "local")
    local_test = _synthetic_scale("test", "local")

    with pytest.raises(ValueError, match="include_global=True"):
        score_machine(
            {"local": (local_train, local_test)},
            BestConfig(representation_mode=representation_mode),
            dataset_key="synthetic_development",
            machine="fan",
        )


def test_internal_and_official_prediction_writers(
    tmp_path: Path,
    synthetic_machine_result: MachineScoreResult,
) -> None:
    predictions = synthetic_machine_result.predictions.copy()
    internal_path = write_internal_predictions(
        predictions.assign(debug_only="not persisted"),
        tmp_path / "predictions" / "fan.csv",
    )
    roundtrip = pd.read_csv(internal_path, dtype={"section": str})
    assert tuple(roundtrip.columns) == INTERNAL_PREDICTION_COLUMNS
    assert len(roundtrip) == len(predictions)
    assert not internal_path.with_suffix(".csv.tmp").exists()

    bearing = predictions.copy()
    bearing["machine_type"] = "bearing"
    combined = pd.concat([predictions, bearing], ignore_index=True)
    official_paths = write_official_files(
        combined,
        tmp_path / "official",
        expected_files_per_machine=len(predictions),
    )
    assert len(official_paths) == 4
    assert {path.name for path in official_paths} == {
        "anomaly_score_bearing_section_00_test.csv",
        "decision_result_bearing_section_00_test.csv",
        "anomaly_score_fan_section_00_test.csv",
        "decision_result_fan_section_00_test.csv",
    }

    fan_score_path = tmp_path / "official" / "anomaly_score_fan_section_00_test.csv"
    with fan_score_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == len(predictions)
    assert all(len(row) == 2 for row in rows)
    assert [row[0] for row in rows] == sorted(predictions["file_name"].tolist())
    assert rows[0][0] != "file_name"

    manifest_path = tmp_path / "official" / "prediction_manifest.json"
    frozen = freeze_prediction_manifest(official_paths, manifest_path)
    assert frozen["status"] == "frozen"
    assert [item["name"] for item in frozen["files"]] == sorted(
        path.name for path in official_paths
    )
    assert all(len(item["sha256"]) == 64 for item in frozen["files"])
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == frozen
    assert not manifest_path.with_suffix(".json.tmp").exists()


def test_staged_search_ranking_and_best_config_roundtrip(tmp_path: Path) -> None:
    space = SearchSpace(
        representation_mode=("global", "local", "local_global"),
        pca_dim=(4,),
        knn_k=(2,),
        local_top_k_ratio=(0.50,),
        knn_ensemble_weight=(0.25, 0.75),
        local_global_local_weight=(0.60, 0.80),
        stage_a_backend_weight=0.50,
        stage_a_local_weight=0.75,
        stage_b_top_configs=1,
    )

    def evaluate(candidate: dict[str, object]) -> dict[str, float | int]:
        representation_score = {
            "global": 0.70,
            "local": 0.80,
            "local_global": 0.90,
        }[str(candidate["representation_mode"])]
        stage_b_gain = 0.0
        if candidate["stage"] == "B":
            stage_b_gain += 0.03 if float(candidate["knn_ensemble_weight"]) == 0.75 else 0.01
            stage_b_gain += (
                0.02 if float(candidate["local_global_local_weight"]) == 0.80 else 0.0
            )
        omega = representation_score + stage_b_gain
        return {
            "official_omega": omega,
            "mean_pauc": omega - 0.01,
            "worst_machine_component": omega - 0.02,
            "machine_count": 7,
        }

    leaderboard, best = staged_global_search(space, evaluate)
    assert len(leaderboard) == 7
    assert leaderboard["rank"].tolist() == list(range(1, 8))
    assert leaderboard["official_omega"].is_monotonic_decreasing
    assert best["stage"] == "B"
    assert best["representation_mode"] == "local_global"
    assert best["knn_ensemble_weight"] == pytest.approx(0.75)
    assert best["local_global_local_weight"] == pytest.approx(0.80)

    search_path, best_path, leaderboard_path = write_search_outputs(
        leaderboard,
        best,
        space,
        config_dir=tmp_path / "configs",
        metrics_dir=tmp_path / "metrics",
        seed=37,
    )
    assert search_path.is_file()
    assert leaderboard_path.is_file()
    saved_payload = json.loads(best_path.read_text(encoding="utf-8"))
    loaded_config = load_best_config(best_path)
    assert loaded_config.seed == 37
    assert loaded_config.config_id == saved_payload["best_config"]["config_id"]


def test_rank_leaderboard_uses_documented_tie_break_order() -> None:
    tied = pd.DataFrame(
        [
            {
                "config_id": "local-global",
                "official_omega": 0.8,
                "mean_pauc": 0.7,
                "worst_machine_component": 0.6,
                "representation_mode": "local_global",
                "pca_dim": 4,
                "knn_k": 1,
            },
            {
                "config_id": "global-large",
                "official_omega": 0.8,
                "mean_pauc": 0.7,
                "worst_machine_component": 0.6,
                "representation_mode": "global",
                "pca_dim": 8,
                "knn_k": 3,
            },
            {
                "config_id": "global-small",
                "official_omega": 0.8,
                "mean_pauc": 0.7,
                "worst_machine_component": 0.6,
                "representation_mode": "global",
                "pca_dim": 4,
                "knn_k": 1,
            },
        ]
    )
    ranked = rank_leaderboard(tied)
    assert ranked["config_id"].tolist() == [
        "global-small",
        "global-large",
        "local-global",
    ]


def test_search_progress_is_invalidated_when_seed_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asd_next_step.dataset as dataset_module
    import asd_next_step.plotting as plotting_module

    space = SearchSpace(
        representation_mode=("global",),
        pca_dim=(2,),
        knn_k=(1,),
        local_top_k_ratio=(1.0,),
        knn_ensemble_weight=(0.5,),
        local_global_local_weight=(0.75,),
        stage_b_top_configs=1,
    )
    dirs = {
        "configs": tmp_path / "configs",
        "metrics": tmp_path / "metrics",
        "figures": tmp_path / "figures",
    }
    score_calls: list[tuple[int, str]] = []
    current_seed = {"value": 11}

    def fake_score(*args: object, **kwargs: object) -> SimpleNamespace:
        del kwargs
        machine = str(args[2])
        score_calls.append((current_seed["value"], machine))
        return SimpleNamespace(predictions=pd.DataFrame({"machine_type": [machine]}))

    components = pd.DataFrame(
        {
            "source_auc": np.full(7, 0.80),
            "target_auc": np.full(7, 0.75),
            "pauc": np.full(7, 0.70),
        }
    )
    monkeypatch.setattr(next_step_cli, "output_dirs", lambda: dirs)
    monkeypatch.setattr(next_step_cli, "load_yaml_config", lambda _path: {})
    monkeypatch.setattr(next_step_cli, "search_space_from_mapping", lambda _payload: space)
    monkeypatch.setattr(next_step_cli, "_runtime", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(next_step_cli, "_audio_config", lambda _args: object())
    monkeypatch.setattr(next_step_cli, "_load_and_score_machine", fake_score)
    monkeypatch.setattr(
        next_step_cli,
        "_metric_result",
        lambda *args, **kwargs: SimpleNamespace(omega=0.75, components=components),
    )
    monkeypatch.setattr(dataset_module, "indexed_dataset", lambda: pd.DataFrame())
    monkeypatch.setattr(plotting_module, "plot_search_leaderboard", lambda *args: None)

    def search_args(seed: int) -> argparse.Namespace:
        return argparse.Namespace(
            all_machines=True,
            config=tmp_path / "synthetic.yaml",
            metric="official_omega",
            seed=seed,
            max_train=None,
            max_test=None,
            reset_search_progress=False,
            batch_size="auto",
            amp=False,
            checkpoint=tmp_path / "synthetic.pth",
            device="cpu",
            local_window=2.0,
            local_hop=1.0,
            include_global=True,
        )

    next_step_cli.command_search(search_args(seed=11))
    first_run_call_count = len(score_calls)
    assert first_run_call_count > 0

    current_seed["value"] = 12
    next_step_cli.command_search(search_args(seed=12))
    assert len(score_calls) == 2 * first_run_call_count


def test_manifest_records_environment_and_stage_outcomes(tmp_path: Path) -> None:
    environment = {
        "torch": {
            "version": "2.synthetic",
            "cuda_version": "12.synthetic",
            "gpus": ["synthetic-gpu"],
        },
        "dataset": {"development": {"status": "synthetic"}},
    }
    manifest = new_manifest(
        environment,
        checkpoint={"sha256": "a" * 64},
        best_config={"config_id": "synthetic-config"},
        seed=73,
    )
    manifest_path = tmp_path / "run_manifest.json"

    assert manifest["schema_version"] == 1
    assert manifest["torch_version"] == "2.synthetic"
    assert manifest["cuda_version"] == "12.synthetic"
    assert manifest["gpus"] == ["synthetic-gpu"]
    assert manifest["checkpoint"]["sha256"] == "a" * 64
    assert manifest["best_config"]["config_id"] == "synthetic-config"
    assert manifest["random_seed"] == 73
    assert "run_timestamp_utc" in manifest
    assert "dataset_record_ids" in manifest

    with timed_stage(manifest, "complete_stage", manifest_path):
        running = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert running["stage_status"]["complete_stage"] == "running"
    completed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert completed["stage_status"]["complete_stage"] == "complete"
    assert completed["elapsed_seconds_by_stage"]["complete_stage"] >= 0.0

    with pytest.raises(RuntimeError, match="synthetic failure"):
        with timed_stage(manifest, "failed_stage", manifest_path):
            raise RuntimeError("synthetic failure")
    failed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert failed["stage_status"]["failed_stage"] == "failed"
    assert failed["elapsed_seconds_by_stage"]["failed_stage"] >= 0.0
    assert not manifest_path.with_suffix(".json.tmp").exists()


def test_official_evaluator_rejects_csv_not_listed_in_frozen_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator_root = tmp_path / "evaluator"
    evaluator_root.mkdir()
    (evaluator_root / "dcase2025_task2_evaluator.py").write_text(
        "# synthetic evaluator placeholder\n",
        encoding="utf-8",
    )
    submission_dir = tmp_path / "submission"
    submission_dir.mkdir()
    frozen_csv = submission_dir / "anomaly_score_fan_section_00_test.csv"
    frozen_csv.write_text("test.wav,0.5\n", encoding="utf-8")
    freeze_prediction_manifest(
        [frozen_csv],
        submission_dir / "prediction_manifest.json",
    )
    unmanifested_csv = submission_dir / "stale_unverified.csv"
    unmanifested_csv.write_text("stale.wav,999\n", encoding="utf-8")

    subprocess_called = {"value": False}

    def fake_subprocess_run(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        subprocess_called["value"] = True
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        next_step_cli,
        "output_dirs",
        lambda: {"root": tmp_path / "next_step_output"},
    )
    monkeypatch.setattr(next_step_cli.subprocess, "run", fake_subprocess_run)

    with pytest.raises(RuntimeError, match="manifest|frozen|unverified"):
        next_step_cli.command_official_evaluator(
            argparse.Namespace(
                evaluator_root=evaluator_root,
                submission_dir=submission_dir,
            )
        )
    assert not subprocess_called["value"]


def _runner_output_dirs(root: Path) -> dict[str, Path]:
    directories = {
        "root": root,
        "configs": root / "configs",
        "metrics": root / "metrics",
        "figures": root / "figures",
        "predictions": root / "predictions",
        "official_submission": root / "official_submission",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def _minimal_internal_predictions(
    machine: str,
    count: int,
    config_id: str,
    *,
    label: str = "normal",
) -> pd.DataFrame:
    scores = np.linspace(0.0, 1.0, count, dtype=np.float32)
    predictions = pd.DataFrame(
        {
            "file_name": [
                f"section_00_{machine}_{index:04d}.wav" for index in range(count)
            ],
            "file_path": [
                f"/synthetic/{machine}/section_00_{machine}_{index:04d}.wav"
                for index in range(count)
            ],
            "machine_type": machine,
            "section": "00",
            "known_domain_if_training_or_development": "source",
            "label_if_available": label,
            "decision": (scores >= 0.5).astype(np.int32),
            "config_id": config_id,
        }
    )
    for column in SCORE_COLUMNS:
        predictions[column] = scores
    return predictions.loc[:, INTERNAL_PREDICTION_COLUMNS]


def test_yaml_calibration_reaches_search_candidates_and_frozen_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asd_next_step.dataset as dataset_module
    import asd_next_step.plotting as plotting_module

    config_path = tmp_path / "panns.yaml"
    config_path.write_text(
        """
calibration:
  folds: 3
  shrinkage_strength: 7.5
  minimum_scale: 0.00002
  threshold_quantile: 0.975
search_space:
  representation_mode: [global]
  pca_dim: [2]
  knn_k: [1]
  local_top_k_ratio: [1.0]
  knn_ensemble_weight: [0.5]
  local_global_local_weight: [0.75]
  stage_a_backend_weight: 0.5
  stage_a_local_weight: 0.75
  stage_b_top_configs: 1
""".strip(),
        encoding="utf-8",
    )
    dirs = _runner_output_dirs(tmp_path / "next_step")
    observed_configs: list[BestConfig] = []

    def fake_score(*args: object, **kwargs: object) -> SimpleNamespace:
        del kwargs
        machine = str(args[2])
        observed_configs.append(args[3])
        return SimpleNamespace(predictions=pd.DataFrame({"machine_type": [machine]}))

    components = pd.DataFrame(
        {
            "source_auc": np.full(7, 0.80),
            "target_auc": np.full(7, 0.75),
            "pauc": np.full(7, 0.70),
        }
    )
    monkeypatch.setattr(next_step_cli, "output_dirs", lambda: dirs)
    monkeypatch.setattr(next_step_cli, "_runtime", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(
        next_step_cli,
        "_audio_config",
        lambda _args: SimpleNamespace(include_global=True),
    )
    monkeypatch.setattr(next_step_cli, "_load_and_score_machine", fake_score)
    monkeypatch.setattr(
        next_step_cli,
        "_metric_result",
        lambda *args, **kwargs: SimpleNamespace(omega=0.75, components=components),
    )
    monkeypatch.setattr(dataset_module, "indexed_dataset", lambda: pd.DataFrame())
    monkeypatch.setattr(plotting_module, "plot_search_leaderboard", lambda *args: None)

    args = argparse.Namespace(
        all_machines=True,
        config=config_path,
        metric="official_omega",
        seed=73,
        max_train=None,
        max_test=None,
        reset_search_progress=False,
        batch_size="auto",
        amp=False,
        checkpoint=tmp_path / "synthetic.pth",
        device="cpu",
        local_window=2.0,
        local_hop=1.0,
        include_global=True,
    )
    next_step_cli.command_search(args)

    expected = CalibrationConfig(
        folds=3,
        shrinkage_strength=7.5,
        minimum_scale=0.00002,
        threshold_quantile=0.975,
    )
    assert observed_configs
    assert all(config.calibration == expected for config in observed_configs)
    frozen = load_best_config(dirs["configs"] / "best_config.json")
    assert frozen.calibration == expected
    search_payload = json.loads(
        (dirs["configs"] / "search_space.json").read_text(encoding="utf-8")
    )
    assert search_payload["calibration"] == {
        "folds": 3,
        "shrinkage_strength": 7.5,
        "minimum_scale": 0.00002,
        "threshold_quantile": 0.975,
    }


def test_subset_development_does_not_overwrite_canonical_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asd_next_step.dataset as dataset_module

    dirs = _runner_output_dirs(tmp_path / "next_step")
    canonical_summary = dirs["metrics"] / "development_summary.json"
    canonical_payload = {"status": "complete", "sentinel": "keep"}
    canonical_summary.write_text(json.dumps(canonical_payload), encoding="utf-8")
    config = BestConfig(representation_mode="local", seed=17)

    def fake_score(*args: object, **kwargs: object) -> SimpleNamespace:
        del kwargs
        machine = str(args[2])
        return SimpleNamespace(
            predictions=_minimal_internal_predictions(machine, 2, config.config_id)
        )

    def fail_canonical_writer(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("Subset Development invoked the canonical output writer")

    monkeypatch.setattr(next_step_cli, "output_dirs", lambda: dirs)
    monkeypatch.setattr(next_step_cli, "load_best_config", lambda _path: config)
    monkeypatch.setattr(next_step_cli, "_runtime", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(
        next_step_cli,
        "_audio_config",
        lambda _args: SimpleNamespace(include_global=False),
    )
    monkeypatch.setattr(next_step_cli, "_load_and_score_machine", fake_score)
    monkeypatch.setattr(next_step_cli, "_write_development_outputs", fail_canonical_writer)
    monkeypatch.setattr(
        next_step_cli,
        "_metric_result",
        lambda *args, **kwargs: SimpleNamespace(omega=0.61),
    )
    monkeypatch.setattr(dataset_module, "indexed_dataset", lambda: pd.DataFrame())

    next_step_cli.command_development(
        argparse.Namespace(
            all_machines=True,
            machine=None,
            best_config=tmp_path / "best.json",
            max_train=20,
            max_test=20,
            batch_size="auto",
            amp=False,
            checkpoint=tmp_path / "synthetic.pth",
            device="cpu",
            local_window=2.0,
            local_hop=1.0,
            include_global=False,
        )
    )

    assert json.loads(canonical_summary.read_text(encoding="utf-8")) == canonical_payload
    subset_summary = json.loads(
        (dirs["metrics"] / "development_subset_summary.json").read_text(encoding="utf-8")
    )
    assert subset_summary["status"] == "subset_only"
    assert subset_summary["prediction_count"] == 14
    development_dir = dirs["predictions"] / "development"
    assert {path.name for path in development_dir.glob("*.csv")} == {
        f"{machine}_subset_predictions.csv"
        for machine in next_step_cli.DEVELOPMENT_MACHINES
    }


@pytest.mark.parametrize(
    ("max_train", "max_test"),
    [(20, None), (None, 20)],
)
def test_subset_evaluation_rejects_official_file_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_train: int | None,
    max_test: int | None,
) -> None:
    monkeypatch.setattr(
        next_step_cli,
        "_runtime",
        lambda *args, **kwargs: pytest.fail("Runtime must not start for invalid subset output"),
    )

    with pytest.raises(ValueError, match="complete Additional Training and Evaluation sets"):
        next_step_cli.command_evaluation(
            argparse.Namespace(
                all_machines=True,
                write_official_files=True,
                max_train=max_train,
                max_test=max_test,
                best_config=tmp_path / "best.json",
            )
        )


def test_run_all_search_validator_rejects_incompatible_context(tmp_path: Path) -> None:
    dirs = _runner_output_dirs(tmp_path / "next_step")
    context_id = "context-compatible"
    space = SearchSpace(
        representation_mode=("local",),
        pca_dim=(2,),
        knn_k=(1,),
        local_top_k_ratio=(1.0,),
        knn_ensemble_weight=(0.5,),
        local_global_local_weight=(0.75,),
        stage_b_top_configs=1,
    )
    best = {
        "representation_mode": "local",
        "pca_dim": 2,
        "knn_k": 1,
        "local_top_k_ratio": 1.0,
        "knn_ensemble_weight": 0.5,
        "local_global_local_weight": 0.75,
        "config_id": "candidate-id",
        "official_omega": 0.75,
        "mean_pauc": 0.70,
        "worst_machine_component": 0.65,
        "machine_count": 7,
    }
    leaderboard = pd.DataFrame([best])
    _, best_path, _ = write_search_outputs(
        leaderboard,
        best,
        space,
        dirs["configs"],
        dirs["metrics"],
        seed=42,
        search_context={"search_context_id": context_id, "details": {}},
    )
    pd.DataFrame(
        [{"config_id": "candidate-id", "search_context_id": context_id}]
    ).to_csv(dirs["configs"] / "development_search_progress.csv", index=False)

    assert next_step_cli._search_outputs_valid(dirs, best_path, context_id)
    assert not next_step_cli._search_outputs_valid(
        dirs,
        best_path,
        "context-from-different-dataset-or-checkpoint",
    )


def test_run_all_development_validator_rejects_incompatible_provenance(
    tmp_path: Path,
) -> None:
    dirs = _runner_output_dirs(tmp_path / "next_step")
    config = BestConfig(representation_mode="local", seed=29)
    prediction_dir = dirs["predictions"] / "development"
    for machine in next_step_cli.DEVELOPMENT_MACHINES:
        write_internal_predictions(
            _minimal_internal_predictions(machine, 200, config.config_id),
            prediction_dir / f"{machine}_predictions.csv",
        )
    next_step_cli.write_json_atomic(
        dirs["metrics"] / "development_summary.json",
        {
            "status": "complete",
            "config_id": config.config_id,
            "provenance": {"execution_context_id": "execution-compatible"},
        },
    )

    assert next_step_cli._development_outputs_valid(
        dirs,
        config,
        "execution-compatible",
    )
    assert not next_step_cli._development_outputs_valid(
        dirs,
        config,
        "execution-from-different-checkpoint-or-audio-config",
    )


def test_run_all_evaluation_validator_rejects_incomplete_predictions(
    tmp_path: Path,
) -> None:
    dirs = _runner_output_dirs(tmp_path / "next_step")
    config = BestConfig(representation_mode="local", seed=31)
    prediction_dir = dirs["predictions"] / "evaluation"
    for machine in next_step_cli.EVALUATION_MACHINES:
        write_internal_predictions(
            _minimal_internal_predictions(
                machine,
                199,
                config.config_id,
                label="unknown",
            ),
            prediction_dir / f"{machine}_predictions.csv",
        )
    next_step_cli.write_json_atomic(
        dirs["metrics"] / "evaluation_summary.json",
        {
            "status": "predictions_frozen",
            "config_id": config.config_id,
            "prediction_count": 200 * len(next_step_cli.EVALUATION_MACHINES),
            "provenance": {"execution_context_id": "execution-compatible"},
        },
    )

    assert not next_step_cli._evaluation_outputs_valid(
        dirs,
        config,
        "execution-compatible",
    )


def test_development_search_score_cache_reuses_structural_scale_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asd_next_step.embeddings as embeddings_module

    scales = {
        "local": (
            _synthetic_scale("train", "local"),
            _synthetic_scale("test", "local"),
        ),
        "global": (
            _synthetic_scale("train", "global", reverse=True),
            _synthetic_scale("test", "global", reverse=True),
        ),
    }
    embedding_loads = 0

    def fake_load_machine_scales(*args: object, **kwargs: object) -> object:
        nonlocal embedding_loads
        del args, kwargs
        embedding_loads += 1
        return scales

    monkeypatch.setattr(
        embeddings_module,
        "load_machine_scales",
        fake_load_machine_scales,
    )
    structural_config = BestConfig(
        representation_mode="local_global",
        pca_dim=5,
        knn_k=2,
        local_top_k_ratio=0.50,
        knn_ensemble_weight=0.25,
        local_global_local_weight=0.60,
        calibration=CalibrationConfig(
            folds=3,
            shrinkage_strength=2.0,
            minimum_scale=1e-6,
            threshold_quantile=0.90,
        ),
        seed=47,
    )
    reweighted_config = replace(
        structural_config,
        knn_ensemble_weight=0.75,
        local_global_local_weight=0.80,
    )
    score_cache = next_step_cli._DevelopmentSearchScoreCache()
    cached_results: list[MachineScoreResult] = []
    fresh_results: list[MachineScoreResult] = []

    for config in (structural_config, reweighted_config):
        cached_results.append(
            score_cache.score(
                train=pd.DataFrame(),
                test=pd.DataFrame(),
                dataset="development",
                machine="fan",
                config=config,
                extractor=None,
                cache=None,
                metadata=None,
                audio_config=SimpleNamespace(include_global=True),
                batch_size="auto",
            )
        )
        fresh_results.append(
            score_machine(
                scales,
                config,
                dataset_key="development",
                machine="fan",
            )
        )

    for cached, fresh in zip(cached_results, fresh_results):
        pd.testing.assert_frame_equal(
            cached.predictions,
            fresh.predictions,
            check_exact=False,
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            cached.oof_final_scores,
            fresh.oof_final_scores,
            rtol=1e-6,
            atol=1e-7,
        )
        assert cached.threshold == pytest.approx(fresh.threshold)
        assert cached.effective_pca_dims == fresh.effective_pca_dims

    assert not np.allclose(
        cached_results[0].predictions["final_anomaly_score"],
        cached_results[1].predictions["final_anomaly_score"],
    )
    assert embedding_loads == 1
    assert score_cache.statistics() == {
        "embedding_hits": 1,
        "embedding_misses": 1,
        "scale_score_hits": 2,
        "scale_score_misses": 2,
        "resident_machine_embedding_sets": 1,
        "resident_structural_scale_results": 2,
    }


def test_check_env_require_cuda_fails_after_writing_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asd_next_step.environment as environment_module

    report = {
        "torch": {
            "available": True,
            "version": "synthetic",
            "cuda_available": False,
            "gpus": [],
        }
    }
    monkeypatch.setattr(environment_module, "collect_environment", lambda **_kwargs: report)
    monkeypatch.setattr(
        environment_module,
        "format_environment_report",
        lambda value: json.dumps(value, sort_keys=True),
    )
    output_path = tmp_path / "cuda_environment.json"

    with pytest.raises(RuntimeError, match="CUDA was required"):
        next_step_cli.command_check_env(
            argparse.Namespace(
                verify_checkpoint=False,
                require_cuda=True,
                output=output_path,
            )
        )

    assert output_path.is_file()
    assert json.loads(output_path.read_text(encoding="utf-8"))["torch"][
        "cuda_available"
    ] is False
