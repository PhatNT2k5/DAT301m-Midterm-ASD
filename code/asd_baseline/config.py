from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = PROJECT_ROOT / "Datasets"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class AudioConfig:
    """Audio and feature-extraction parameters.

    The optimized defaults keep the original tensor shape `(320, 128, 2)` for
    compatibility, but avoid two weaknesses of the first midterm run:
    per-clip max dB normalization and zero-valued time padding.
    """

    sample_rate: int = 16_000
    target_seconds: float = 10.0
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 128
    n_mfcc: int = 40
    target_frames: int = 320

    # Feature ablation switch: "fusion", "logmel", or "mfcc".
    feature_mode: str = "fusion"

    # Defaults are energy-preserving. Enable these only for an ablation.
    peak_normalize: bool = False
    trim_silence: bool = False
    trim_top_db: int = 30

    # "constant" uses ref=1.0; "max" reproduces the old per-clip ref=np.max.
    mel_db_ref: str = "constant"
    mel_top_db: float = 80.0

    # Edge padding avoids adding artificial 0 dB frames to log-mel tensors.
    pad_mode: str = "edge"

    @property
    def target_samples(self) -> int:
        return int(self.sample_rate * self.target_seconds)


@dataclass(frozen=True)
class TrainConfig:
    """Training parameters for the optimized reproducible baseline."""

    batch_size: int = 32
    epochs: int = 60
    validation_split: float = 0.1
    learning_rate: float = 1e-3
    seed: int = 42

    patience: int = 8
    lr_patience: int = 3
    min_learning_rate: float = 1e-5

    # "regularized" is the optimized default. "lite" keeps a smaller model.
    model_variant: str = "regularized"
    weight_decay: float = 1e-5
    noise_std: float = 0.03


DEVELOPMENT_MACHINES = (
    "bearing",
    "fan",
    "gearbox",
    "slider",
    "ToyCar",
    "ToyTrain",
    "valve",
)

ADDITIONAL_MACHINES = (
    "AutoTrash",
    "BandSealer",
    "CoffeeGrinder",
    "HomeCamera",
    "Polisher",
    "ScrewFeeder",
    "ToyPet",
    "ToyRCCar",
)
