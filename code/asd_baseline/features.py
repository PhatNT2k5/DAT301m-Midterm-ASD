from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np

from .config import AudioConfig


@dataclass
class FeatureNormalizer:
    """Z-score normalizer fitted on normal training features.

    `per_bin` is the optimized default: each frequency bin and channel gets its
    own mean/std, computed across clips and time frames. This is a better match
    for log-mel/MFCC tensors than one global mean/std per channel.
    """

    mean: np.ndarray
    std: np.ndarray
    mode: str = "per_bin"

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / (self.std + 1e-8)).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean, std=self.std, mode=np.array(self.mode))

    @classmethod
    def load(cls, path: Path) -> "FeatureNormalizer":
        with np.load(path, allow_pickle=False) as data:
            mode = str(data["mode"]) if "mode" in data.files else "per_channel"
            return cls(mean=data["mean"].astype(np.float32), std=data["std"].astype(np.float32), mode=mode)

    @classmethod
    def from_features(cls, x: np.ndarray, mode: str = "per_bin") -> "FeatureNormalizer":
        if x.ndim != 4:
            raise ValueError(f"Expected feature batch with shape (N, T, F, C), got {x.shape}")

        if mode == "per_bin":
            # Shape: (1, 1, F, C)
            mean = x.mean(axis=(0, 1), keepdims=True)
            std = x.std(axis=(0, 1), keepdims=True)
        elif mode == "per_channel":
            # Backward-compatible behavior from the original project.
            # Shape: (1, 1, 1, C)
            mean = x.mean(axis=(0, 1, 2), keepdims=True)
            std = x.std(axis=(0, 1, 2), keepdims=True)
        else:
            raise ValueError(f"Unknown normalizer mode: {mode}")

        std = np.maximum(std, 1e-6)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32), mode=mode)


def _validate_audio_config(cfg: AudioConfig) -> None:
    if cfg.feature_mode not in {"fusion", "logmel", "mfcc"}:
        raise ValueError("feature_mode must be one of: fusion, logmel, mfcc")
    if cfg.mel_db_ref not in {"constant", "max"}:
        raise ValueError("mel_db_ref must be either 'constant' or 'max'")
    if cfg.pad_mode not in {"edge", "min", "constant"}:
        raise ValueError("pad_mode must be one of: edge, min, constant")
    if cfg.target_samples <= 0:
        raise ValueError("target_seconds must produce a positive number of samples")
    if cfg.target_frames <= 0:
        raise ValueError("target_frames must be positive")


def load_audio(path: str | Path, cfg: AudioConfig) -> np.ndarray:
    """Load mono audio, optionally trim/normalize, then center-crop or pad.

    Peak normalization is now optional because anomaly cues can live in absolute
    energy. Keeping it disabled by default was the most important preprocessing
    change after inspecting the weak midterm score distributions.
    """

    _validate_audio_config(cfg)
    y, _ = librosa.load(path, sr=cfg.sample_rate, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty audio file: {path}")

    if cfg.trim_silence:
        trimmed, _ = librosa.effects.trim(y, top_db=cfg.trim_top_db)
        if trimmed.size > 0:
            y = trimmed

    if cfg.peak_normalize:
        peak = float(np.max(np.abs(y)))
        if peak > 0.0:
            y = y / peak

    if y.shape[0] < cfg.target_samples:
        y = np.pad(y, (0, cfg.target_samples - y.shape[0]), mode="constant")
    elif y.shape[0] > cfg.target_samples:
        start = (y.shape[0] - cfg.target_samples) // 2
        y = y[start : start + cfg.target_samples]

    return y.astype(np.float32)


def _fix_frames(x: np.ndarray, target_frames: int, pad_mode: str = "edge") -> np.ndarray:
    """Pad/crop a time-feature matrix to a fixed frame count."""

    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix (frames, bins), got {x.shape}")

    if x.shape[0] < target_frames:
        pad = target_frames - x.shape[0]
        if pad_mode == "edge":
            x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
        elif pad_mode == "min":
            pad_values = np.repeat(np.min(x, axis=0, keepdims=True), pad, axis=0)
            x = np.concatenate([x, pad_values], axis=0)
        elif pad_mode == "constant":
            x = np.pad(x, ((0, pad), (0, 0)), mode="constant")
        else:
            raise ValueError(f"Unknown pad_mode: {pad_mode}")
    elif x.shape[0] > target_frames:
        start = (x.shape[0] - target_frames) // 2
        x = x[start : start + target_frames]
    return x.astype(np.float32)


def _pad_or_crop_bins(x: np.ndarray, target_bins: int, pad_value: float = 0.0) -> np.ndarray:
    if x.shape[1] < target_bins:
        pad = target_bins - x.shape[1]
        x = np.pad(x, ((0, 0), (0, pad)), mode="constant", constant_values=pad_value)
    elif x.shape[1] > target_bins:
        x = x[:, :target_bins]
    return x.astype(np.float32)


def _log_mel_spectrogram(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        power=2.0,
    )
    ref = np.max if cfg.mel_db_ref == "max" else 1.0
    log_mel = librosa.power_to_db(mel, ref=ref, top_db=cfg.mel_top_db).T
    return _fix_frames(log_mel, cfg.target_frames, cfg.pad_mode)


def _mfcc_stack(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    mfcc_full = np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0).T
    mfcc_full = _fix_frames(mfcc_full, cfg.target_frames, cfg.pad_mode)
    return _pad_or_crop_bins(mfcc_full, cfg.n_mels, pad_value=0.0)


def extract_feature(path: str | Path, cfg: AudioConfig) -> np.ndarray:
    """Extract one feature tensor.

    Returns:
        fusion: shape (T, 128, 2)
        logmel: shape (T, 128, 1)
        mfcc:   shape (T, 128, 1)
    """

    _validate_audio_config(cfg)
    y = load_audio(path, cfg)
    log_mel = _log_mel_spectrogram(y, cfg)
    mfcc_full = _mfcc_stack(y, cfg)

    if cfg.feature_mode == "fusion":
        feature = np.stack([log_mel, mfcc_full], axis=-1)
    elif cfg.feature_mode == "logmel":
        feature = log_mel[..., None]
    elif cfg.feature_mode == "mfcc":
        feature = mfcc_full[..., None]
    else:
        raise ValueError(f"Unknown feature_mode: {cfg.feature_mode}")

    return feature.astype(np.float32)


def extract_feature_batch(paths: Iterable[str | Path], cfg: AudioConfig) -> np.ndarray:
    paths = list(paths)
    if not paths:
        raise ValueError("Cannot extract features from an empty path list")
    return np.stack([extract_feature(path, cfg) for path in paths], axis=0).astype(np.float32)


def make_time_patches(
    x: np.ndarray,
    patch_frames: int = 64,
    hop_frames: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a feature batch into overlapping time patches.

    Args:
        x: Feature batch with shape (N, T, F, C).
        patch_frames: Number of time frames per patch.
        hop_frames: Step size between consecutive patches.

    Returns:
        patches: Shape (N, P, patch_frames, F, C).
        starts: Start frame index for each of the P patches.
    """

    if x.ndim != 4:
        raise ValueError(f"Expected feature batch with shape (N, T, F, C), got {x.shape}")
    if patch_frames <= 0:
        raise ValueError("patch_frames must be positive")
    if hop_frames <= 0:
        raise ValueError("hop_frames must be positive")

    total_frames = x.shape[1]
    if patch_frames > total_frames:
        raise ValueError(f"patch_frames={patch_frames} cannot exceed total frames={total_frames}")

    starts = list(range(0, total_frames - patch_frames + 1, hop_frames))
    last_start = total_frames - patch_frames
    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    patches = np.stack([x[:, start : start + patch_frames, :, :] for start in starts], axis=1)
    return patches.astype(np.float32), np.array(starts, dtype=np.int32)
