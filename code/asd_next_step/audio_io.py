"""Energy-preserving audio loading and local-window construction for PANNs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class AudioSegment:
    """One fixed-length local waveform and its position in the original clip."""

    waveform: np.ndarray
    start_seconds: float
    end_seconds: float
    padded: bool

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


def _as_mono_float32(audio: np.ndarray) -> np.ndarray:
    array = np.asarray(audio)
    if array.ndim == 2:
        array = np.mean(array, axis=1)
    elif array.ndim != 1:
        raise ValueError(f"Expected mono or channel-last audio, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("Audio must contain at least one sample")
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError("Audio contains NaN or infinite samples")
    return array


def resample_audio(
    waveform: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = 16_000,
) -> np.ndarray:
    """Resample without peak normalization or silence trimming."""

    if original_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive")
    waveform = _as_mono_float32(waveform)
    if original_sample_rate == target_sample_rate:
        return waveform

    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError("scipy is required to resample audio") from exc

    divisor = math.gcd(int(original_sample_rate), int(target_sample_rate))
    up = int(target_sample_rate) // divisor
    down = int(original_sample_rate) // divisor
    resampled = resample_poly(waveform, up=up, down=down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def load_audio(path: str | Path, sample_rate: int = 16_000) -> np.ndarray:
    """Load a clip as mono float32 while preserving its absolute amplitude."""

    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile is required to load DCASE WAV files") from exc

    waveform, original_sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=False,
    )
    waveform = _as_mono_float32(waveform)
    return resample_audio(waveform, int(original_sample_rate), int(sample_rate))


def segment_waveform(
    waveform: np.ndarray,
    sample_rate: int = 16_000,
    window_seconds: float = 2.0,
    hop_seconds: float = 1.0,
) -> list[AudioSegment]:
    """Split a waveform into hop-aligned windows that cover the entire clip.

    Full windows keep the requested hop.  If the last full window does not
    reach the end of the clip, one final hop-aligned window is zero-padded.
    A 10 s clip therefore produces 9 windows and a 12 s clip produces 11.
    """

    waveform = _as_mono_float32(waveform)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if window_seconds <= 0 or hop_seconds <= 0:
        raise ValueError("window_seconds and hop_seconds must be positive")

    window_samples = int(round(float(window_seconds) * sample_rate))
    hop_samples = int(round(float(hop_seconds) * sample_rate))
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("Window and hop must produce at least one sample")
    if hop_samples > window_samples:
        raise ValueError("hop_seconds cannot exceed window_seconds when full coverage is required")

    sample_count = int(waveform.shape[0])
    if sample_count <= window_samples:
        starts = [0]
    else:
        starts = list(range(0, sample_count - window_samples + 1, hop_samples))
        if starts[-1] + window_samples < sample_count:
            starts.append(starts[-1] + hop_samples)

    segments: list[AudioSegment] = []
    for start in starts:
        actual_end = min(start + window_samples, sample_count)
        segment = waveform[start:actual_end]
        padded = segment.shape[0] < window_samples
        if padded:
            segment = np.pad(segment, (0, window_samples - segment.shape[0]), mode="constant")
        segments.append(
            AudioSegment(
                waveform=np.ascontiguousarray(segment, dtype=np.float32),
                start_seconds=float(start / sample_rate),
                end_seconds=float(actual_end / sample_rate),
                padded=bool(padded),
            )
        )
    return segments


def load_clip_audio(
    path: str | Path,
    sample_rate: int = 16_000,
    window_seconds: float = 2.0,
    hop_seconds: float = 1.0,
) -> tuple[np.ndarray, list[AudioSegment]]:
    """Load one global waveform and construct its local PANNs windows."""

    waveform = load_audio(path, sample_rate=sample_rate)
    segments = segment_waveform(
        waveform,
        sample_rate=sample_rate,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    )
    return waveform, segments


def group_waveforms_by_length(
    waveforms: Sequence[np.ndarray] | Iterable[np.ndarray],
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Group waveforms without padding so global PANNs pooling stays unbiased."""

    groups: dict[int, list[tuple[int, np.ndarray]]] = {}
    for index, waveform in enumerate(waveforms):
        mono = _as_mono_float32(waveform)
        groups.setdefault(int(mono.shape[0]), []).append((index, mono))
    return groups

