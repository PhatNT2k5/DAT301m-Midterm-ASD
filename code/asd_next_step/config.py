"""Configuration and filesystem conventions for the PANNs next-step pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = PROJECT_ROOT / "Datasets"
NEXT_STEP_ROOT = PROJECT_ROOT / "outputs" / "next_step"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "panns_next_step.yaml"

DEVELOPMENT_MACHINES = (
    "bearing",
    "fan",
    "gearbox",
    "slider",
    "ToyCar",
    "ToyTrain",
    "valve",
)

EVALUATION_MACHINES = (
    "AutoTrash",
    "BandSealer",
    "CoffeeGrinder",
    "HomeCamera",
    "Polisher",
    "ScrewFeeder",
    "ToyPet",
    "ToyRCCar",
)

DATASET_NAMES = {
    "development": "Development dataset",
    "additional": "Additional training dataset",
    "evaluation": "Evaluation dataset",
}

DATASET_RECORD_IDS = {
    "development": "15097779",
    "additional": "15392814",
    "evaluation": "15519362",
}

PANN_CHECKPOINT_NAME = "Cnn14_16k_mAP=0.438.pth"
PANN_CHECKPOINT_URL = (
    "https://zenodo.org/records/3987831/files/"
    "Cnn14_16k_mAP%3D0.438.pth?download=1"
)
PANN_CHECKPOINT_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"
PANN_CHECKPOINT_PATH = NEXT_STEP_ROOT / "checkpoints" / PANN_CHECKPOINT_NAME


@dataclass(frozen=True)
class PannsAudioConfig:
    sample_rate: int = 16_000
    window_size: int = 512
    hop_size: int = 160
    mel_bins: int = 64
    fmin: int = 50
    fmax: int = 8_000
    local_window_seconds: float = 2.0
    local_hop_seconds: float = 1.0
    include_global: bool = True
    mono: bool = True
    peak_normalize: bool = False
    trim_silence: bool = False

    def validate(self) -> None:
        if self.sample_rate != 16_000:
            raise ValueError("Cnn14_16k requires sample_rate=16000")
        if self.window_size != 512 or self.hop_size != 160:
            raise ValueError("Cnn14_16k requires window_size=512 and hop_size=160")
        if self.mel_bins != 64 or self.fmin != 50 or self.fmax != 8_000:
            raise ValueError("Cnn14_16k requires mel_bins=64, fmin=50, fmax=8000")
        if self.local_window_seconds <= 0 or self.local_hop_seconds <= 0:
            raise ValueError("Local window and hop must be positive")


@dataclass(frozen=True)
class CalibrationConfig:
    folds: int = 5
    shrinkage_strength: float = 20.0
    minimum_scale: float = 1e-6
    threshold_quantile: float = 0.99

    def validate(self) -> None:
        if self.folds < 2:
            raise ValueError("Calibration requires at least two folds")
        if self.shrinkage_strength < 0:
            raise ValueError("shrinkage_strength must be non-negative")
        if self.minimum_scale <= 0:
            raise ValueError("minimum_scale must be positive")
        if not 0.0 < self.threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be in (0, 1)")


@dataclass(frozen=True)
class SearchSpace:
    representation_mode: tuple[str, ...] = ("local", "global", "local_global")
    pca_dim: tuple[int, ...] = (64, 128, 256)
    knn_k: tuple[int, ...] = (3, 5, 10)
    local_top_k_ratio: tuple[float, ...] = (0.20, 0.33, 0.50)
    knn_ensemble_weight: tuple[float, ...] = (0.25, 0.50, 0.75)
    local_global_local_weight: tuple[float, ...] = (0.60, 0.75)
    stage_a_backend_weight: float = 0.50
    stage_a_local_weight: float = 0.75
    stage_b_top_configs: int = 10


@dataclass(frozen=True)
class BestConfig:
    representation_mode: str = "local_global"
    pca_dim: int = 128
    knn_k: int = 5
    local_top_k_ratio: float = 0.33
    knn_ensemble_weight: float = 0.50
    local_global_local_weight: float = 0.75
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    seed: int = 42

    def validate(self) -> None:
        if self.representation_mode not in {"local", "global", "local_global"}:
            raise ValueError("Unknown representation_mode")
        if self.pca_dim < 1 or self.knn_k < 1:
            raise ValueError("pca_dim and knn_k must be positive")
        for name, value in (
            ("local_top_k_ratio", self.local_top_k_ratio),
            ("knn_ensemble_weight", self.knn_ensemble_weight),
            ("local_global_local_weight", self.local_global_local_weight),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        self.calibration.validate()

    @property
    def config_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def output_dirs(root: Path = NEXT_STEP_ROOT, create: bool = True) -> dict[str, Path]:
    paths = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "embeddings": root / "embeddings",
        "projections": root / "projections",
        "memory_banks": root / "memory_banks",
        "calibration": root / "calibration",
        "configs": root / "configs",
        "metrics": root / "metrics",
        "predictions": root / "predictions",
        "official_submission": root / "official_submission",
        "figures": root / "figures",
        "logs": root / "logs",
    }
    if create:
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
    return paths


def _tuple_values(values: Any, cast: type) -> tuple[Any, ...]:
    if not isinstance(values, (list, tuple)):
        raise TypeError("Search-space values must be lists")
    return tuple(cast(value) for value in values)


def load_yaml_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the next-step config") from exc

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def search_space_from_mapping(payload: Mapping[str, Any]) -> SearchSpace:
    raw = payload.get("search_space", payload)
    defaults = SearchSpace()
    return SearchSpace(
        representation_mode=_tuple_values(
            raw.get("representation_mode", defaults.representation_mode), str
        ),
        pca_dim=_tuple_values(raw.get("pca_dim", defaults.pca_dim), int),
        knn_k=_tuple_values(raw.get("knn_k", defaults.knn_k), int),
        local_top_k_ratio=_tuple_values(
            raw.get("local_top_k_ratio", defaults.local_top_k_ratio), float
        ),
        knn_ensemble_weight=_tuple_values(
            raw.get("knn_ensemble_weight", defaults.knn_ensemble_weight), float
        ),
        local_global_local_weight=_tuple_values(
            raw.get("local_global_local_weight", defaults.local_global_local_weight), float
        ),
        stage_a_backend_weight=float(
            raw.get("stage_a_backend_weight", defaults.stage_a_backend_weight)
        ),
        stage_a_local_weight=float(
            raw.get("stage_a_local_weight", defaults.stage_a_local_weight)
        ),
        stage_b_top_configs=int(raw.get("stage_b_top_configs", defaults.stage_b_top_configs)),
    )


def best_config_from_mapping(payload: Mapping[str, Any]) -> BestConfig:
    raw_calibration = payload.get("calibration", {})
    calibration = CalibrationConfig(
        folds=int(raw_calibration.get("folds", 5)),
        shrinkage_strength=float(raw_calibration.get("shrinkage_strength", 20.0)),
        minimum_scale=float(raw_calibration.get("minimum_scale", 1e-6)),
        threshold_quantile=float(raw_calibration.get("threshold_quantile", 0.99)),
    )
    config = BestConfig(
        representation_mode=str(payload.get("representation_mode", "local_global")),
        pca_dim=int(payload.get("pca_dim", 128)),
        knn_k=int(payload.get("knn_k", 5)),
        local_top_k_ratio=float(payload.get("local_top_k_ratio", 0.33)),
        knn_ensemble_weight=float(payload.get("knn_ensemble_weight", 0.50)),
        local_global_local_weight=float(payload.get("local_global_local_weight", 0.75)),
        calibration=calibration,
        seed=int(payload.get("seed", 42)),
    )
    config.validate()
    return config


def load_best_config(path: Path) -> BestConfig:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "best_config" in payload:
        payload = payload["best_config"]
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return best_config_from_mapping(payload)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)
