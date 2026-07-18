"""Official PANNs checkpoint management and frozen Cnn14_16k inference."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .audio_io import AudioSegment, group_waveforms_by_length
from .config import (
    PANN_CHECKPOINT_MD5,
    PANN_CHECKPOINT_PATH,
    PANN_CHECKPOINT_URL,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    # ``python code/run_panns_next_step.py`` puts only ``code/`` on sys.path.
    # Add the repository root so the explicitly vendored third-party package is
    # importable without changing the user's global Python environment.
    sys.path.insert(0, str(PROJECT_ROOT))

from third_party.panns.models import Cnn14_16k  # noqa: E402


DEFAULT_CHECKPOINT_PATH = PANN_CHECKPOINT_PATH
CHECKPOINT_URL = PANN_CHECKPOINT_URL
EXPECTED_MD5 = PANN_CHECKPOINT_MD5
EXPECTED_SIZE = 358_668_570
EMBEDDING_DIMENSION = 2_048


class CheckpointIntegrityError(RuntimeError):
    """Raised when the official checkpoint fails its fixed MD5 check."""


@dataclass(frozen=True)
class CheckpointMetadata:
    path: str
    url: str
    size: int
    md5: str
    sha256: str
    verified_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_file(path: Path) -> tuple[str, str, int]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return md5.hexdigest(), sha256.hexdigest(), size


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class CheckpointManager:
    """Download, resume, and verify the fixed official Cnn14_16k checkpoint."""

    def __init__(
        self,
        path: str | Path = DEFAULT_CHECKPOINT_PATH,
        url: str = CHECKPOINT_URL,
        expected_md5: str = EXPECTED_MD5,
        expected_size: int | None = EXPECTED_SIZE,
        timeout: tuple[float, float] = (15.0, 120.0),
        retries: int = 4,
    ) -> None:
        self.path = Path(path)
        self.url = str(url)
        self.expected_md5 = expected_md5.lower()
        self.expected_size = int(expected_size) if expected_size is not None else None
        self.timeout = timeout
        self.retries = int(retries)
        if len(self.expected_md5) != 32:
            raise ValueError("expected_md5 must contain 32 hexadecimal characters")
        if self.retries < 1:
            raise ValueError("retries must be at least one")

    @property
    def metadata_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".metadata.json")

    @property
    def partial_path(self) -> Path:
        return self.path.with_name(self.path.name + ".part")

    def verify_path(self, path: str | Path) -> CheckpointMetadata:
        candidate = Path(path)
        if not candidate.is_file():
            raise FileNotFoundError(f"PANNs checkpoint not found: {candidate}")
        md5, sha256, size = _hash_file(candidate)
        if self.expected_size is not None and size != self.expected_size:
            raise CheckpointIntegrityError(
                f"Checkpoint size mismatch for {candidate}: expected "
                f"{self.expected_size}, found {size}"
            )
        if md5.lower() != self.expected_md5:
            raise CheckpointIntegrityError(
                f"Checkpoint MD5 mismatch for {candidate}: expected "
                f"{self.expected_md5}, found {md5}"
            )
        return CheckpointMetadata(
            path=str(candidate.resolve()),
            url=self.url,
            size=size,
            md5=md5.lower(),
            sha256=sha256.lower(),
            verified_at=datetime.now(timezone.utc).isoformat(),
        )

    def verify(self) -> CheckpointMetadata:
        metadata = self.verify_path(self.path)
        _write_json_atomic(self.metadata_path, metadata.to_dict())
        return metadata

    def ensure(self, download: bool = True, resume: bool = True) -> CheckpointMetadata:
        if self.path.is_file():
            return self.verify()
        if not download:
            raise FileNotFoundError(
                f"PANNs checkpoint is missing at {self.path}; enable download to fetch it"
            )
        self._download(resume=resume)
        metadata = self.verify_path(self.partial_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.partial_path, self.path)
        _write_json_atomic(self.metadata_path, metadata.to_dict() | {"path": str(self.path.resolve())})
        return CheckpointMetadata(**(metadata.to_dict() | {"path": str(self.path.resolve())}))

    def _download(self, resume: bool) -> None:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("requests is required to download the PANNs checkpoint") from exc

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not resume and self.partial_path.exists():
            self.partial_path.unlink()
        if self.expected_size is not None and self.partial_path.exists():
            if self.partial_path.stat().st_size > self.expected_size:
                self.partial_path.unlink()

        last_error: Exception | None = None
        for attempt in range(self.retries):
            offset = self.partial_path.stat().st_size if self.partial_path.exists() else 0
            headers = {"User-Agent": "DAT301m-PANNs-checkpoint/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                with requests.get(
                    self.url,
                    headers=headers,
                    stream=True,
                    timeout=self.timeout,
                    allow_redirects=True,
                ) as response:
                    if response.status_code == 416 and offset:
                        if self.expected_size is None or offset == self.expected_size:
                            md5, _, _ = _hash_file(self.partial_path)
                            if md5.lower() == self.expected_md5:
                                return
                            self.partial_path.unlink()
                            raise OSError("Completed partial checkpoint failed its MD5 check")
                        self.partial_path.unlink()
                        raise OSError("Server rejected an incomplete resume range")
                    response.raise_for_status()
                    append = offset > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    with self.partial_path.open(mode) as handle:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                        handle.flush()
                        os.fsync(handle.fileno())

                if self.expected_size is None or self.partial_path.stat().st_size == self.expected_size:
                    md5, _, _ = _hash_file(self.partial_path)
                    if md5.lower() != self.expected_md5:
                        self.partial_path.unlink()
                        raise OSError(
                            f"Downloaded checkpoint MD5 mismatch: expected {self.expected_md5}, "
                            f"found {md5}"
                        )
                    return
                raise OSError(
                    f"Incomplete checkpoint: found {self.partial_path.stat().st_size} bytes, "
                    f"expected {self.expected_size}"
                )
            except (requests.RequestException, OSError) as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2**attempt, 8))

        raise RuntimeError(
            f"Unable to download PANNs checkpoint after {self.retries} attempts"
        ) from last_error


def _checkpoint_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model", "state_dict", "model_state_dict"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                payload = candidate
                break
    if not isinstance(payload, Mapping):
        raise CheckpointIntegrityError("Checkpoint does not contain a model state dictionary")

    state: dict[str, torch.Tensor] = {}
    for raw_key, value in payload.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = str(raw_key)
        if key.startswith("module."):
            key = key[len("module.") :]
        state[key] = value
    if not state:
        raise CheckpointIntegrityError("Checkpoint model state dictionary is empty")
    return state


def load_panns_model(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Cnn14_16k:
    """Load all Cnn14 core weights while allowing only official frontend keys."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"PANNs checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except (TypeError, pickle.UnpicklingError) as exc:
        # The official 2020 checkpoint contains NumPy scalar metadata that the
        # modern restricted unpickler rejects.  A legacy pickle load is allowed
        # only after the bytes match the fixed official size and MD5; arbitrary
        # user-provided checkpoints never reach this fallback.
        CheckpointManager(checkpoint_path).verify_path(checkpoint_path)
        try:
            payload = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(checkpoint_path, map_location=map_location)
    checkpoint_state = _checkpoint_state_dict(payload)

    model = Cnn14_16k()
    model_state = model.state_dict()
    frontend_prefixes = (
        "spectrogram_extractor.",
        "logmel_extractor.",
        "spec_augmenter.",
    )
    unexpected_core = sorted(
        key
        for key in checkpoint_state
        if key not in model_state and not key.startswith(frontend_prefixes)
    )
    missing_core = sorted(key for key in model_state if key not in checkpoint_state)
    mismatched = sorted(
        key
        for key in model_state.keys() & checkpoint_state.keys()
        if tuple(model_state[key].shape) != tuple(checkpoint_state[key].shape)
    )
    if missing_core or unexpected_core or mismatched:
        raise CheckpointIntegrityError(
            "Checkpoint is incompatible with Cnn14_16k core weights: "
            f"missing={missing_core[:8]}, unexpected={unexpected_core[:8]}, "
            f"shape_mismatch={mismatched[:8]}"
        )

    core_state = {key: checkpoint_state[key] for key in model_state}
    model.load_state_dict(core_state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {resolved}")
    return resolved


def _batch_candidates(batch_size: int | str) -> list[int]:
    standard = [32, 16, 8, 4, 1]
    if batch_size == "auto":
        return standard
    requested = int(batch_size)
    if requested < 1:
        raise ValueError("batch_size must be positive or 'auto'")
    return [requested] + [value for value in standard if value < requested]


def _is_out_of_memory(error: RuntimeError) -> bool:
    oom_type = getattr(torch, "OutOfMemoryError", ())
    return (bool(oom_type) and isinstance(error, oom_type)) or "out of memory" in str(error).lower()


class PannsEmbeddingExtractor:
    """Frozen Cnn14_16k extractor with exact-length batching and OOM retry."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        device: str | torch.device = "auto",
        amp: bool = True,
        download_if_missing: bool = False,
    ) -> None:
        manager = CheckpointManager(checkpoint_path)
        metadata = manager.ensure(download=download_if_missing, resume=True)
        self.checkpoint_metadata = metadata
        self.checkpoint_sha256 = metadata.sha256
        self.device = _resolve_device(device)
        self.amp = bool(amp and self.device.type == "cuda")
        self.model = load_panns_model(checkpoint_path, map_location="cpu")
        self.model.to(self.device)
        self.model.eval()

    def extract(
        self,
        waveforms: Sequence[np.ndarray | torch.Tensor],
        batch_size: int | str = "auto",
    ) -> np.ndarray:
        if not waveforms:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

        numpy_waveforms: list[np.ndarray] = []
        for waveform in waveforms:
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().cpu().numpy()
            array = np.asarray(waveform, dtype=np.float32)
            if array.ndim != 1 or array.size == 0:
                raise ValueError(f"Each waveform must be a non-empty 1D array, got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError("Waveform contains NaN or infinite samples")
            numpy_waveforms.append(np.ascontiguousarray(array))

        output = np.empty((len(numpy_waveforms), EMBEDDING_DIMENSION), dtype=np.float32)
        groups = group_waveforms_by_length(numpy_waveforms)
        candidates = _batch_candidates(batch_size)
        for items in groups.values():
            indices = [item[0] for item in items]
            equal_length = [item[1] for item in items]
            output[indices] = self._extract_equal_length(equal_length, candidates)

        if not np.all(np.isfinite(output)):
            raise RuntimeError("PANNs produced non-finite embeddings")
        return output

    def _extract_equal_length(
        self,
        waveforms: Sequence[np.ndarray],
        candidates: Sequence[int],
    ) -> np.ndarray:
        result = np.empty((len(waveforms), EMBEDDING_DIMENSION), dtype=np.float32)
        offset = 0
        candidate_index = 0
        with torch.inference_mode():
            while offset < len(waveforms):
                current_size = min(candidates[candidate_index], len(waveforms) - offset)
                batch_array = np.stack(waveforms[offset : offset + current_size], axis=0)
                batch = torch.from_numpy(batch_array)
                if self.device.type == "cuda":
                    batch = batch.pin_memory()
                try:
                    batch = batch.to(
                        self.device,
                        dtype=torch.float32,
                        non_blocking=self.device.type == "cuda",
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16,
                        enabled=self.amp,
                    ):
                        embedding = self.model(batch)["embedding"]
                    if tuple(embedding.shape) != (current_size, EMBEDDING_DIMENSION):
                        raise RuntimeError(
                            "Unexpected PANNs embedding shape: "
                            f"expected {(current_size, EMBEDDING_DIMENSION)}, "
                            f"got {tuple(embedding.shape)}"
                        )
                    result[offset : offset + current_size] = (
                        embedding.float().cpu().numpy()
                    )
                    offset += current_size
                except RuntimeError as exc:
                    if not _is_out_of_memory(exc) or candidate_index + 1 >= len(candidates):
                        raise
                    del batch
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    candidate_index += 1
        return result


PannsCnn14Extractor = PannsEmbeddingExtractor


def extract_clip_embeddings(
    extractor: PannsEmbeddingExtractor,
    global_waveform: np.ndarray,
    local_segments: Sequence[AudioSegment | np.ndarray],
    batch_size: int | str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract local and global embeddings while retaining input order."""

    local_waveforms = [
        segment.waveform if isinstance(segment, AudioSegment) else np.asarray(segment)
        for segment in local_segments
    ]
    combined = local_waveforms + [np.asarray(global_waveform)]
    embeddings = extractor.extract(combined, batch_size=batch_size)
    return embeddings[:-1], embeddings[-1]
