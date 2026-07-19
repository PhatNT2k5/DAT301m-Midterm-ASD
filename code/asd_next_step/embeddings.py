"""Dataset-level orchestration around per-clip PANNs embedding caches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .config import DATASETS_ROOT, PannsAudioConfig


EMBEDDING_EXTRACTION_SCHEMA_VERSION = 2
PANN_EXTRACTOR_SCHEMA = "frozen-panns-cnn14-16k-extractor-v1"
PANN_MODEL_SCHEMA = "official-panns-cnn14-16k-core-2048-v1"
PANN_FRONTEND_SCHEMA = "torch-stft-power-slaney-logmel-db-v1"


@dataclass(frozen=True)
class ScaleEmbeddings:
    vectors: np.ndarray
    clip_ids: np.ndarray
    domains: np.ndarray
    sections: np.ndarray
    file_paths: np.ndarray
    file_names: np.ndarray
    labels: np.ndarray
    segment_starts: np.ndarray
    segment_ends: np.ndarray
    scale: str

    def __post_init__(self) -> None:
        vectors = np.asarray(self.vectors)
        if vectors.ndim != 2:
            raise ValueError(f"Expected (N, D) vectors, got {vectors.shape}")
        expected = vectors.shape[0]
        for name in (
            "clip_ids",
            "domains",
            "sections",
            "file_paths",
            "file_names",
            "labels",
            "segment_starts",
            "segment_ends",
        ):
            values = np.asarray(getattr(self, name))
            if len(values) != expected:
                raise ValueError(f"{name} has {len(values)} rows; expected {expected}")
        if self.scale not in {"local", "global"}:
            raise ValueError("scale must be local or global")

    @property
    def unique_clip_ids(self) -> np.ndarray:
        return np.unique(self.clip_ids.astype(str))

    def subset(self, mask: np.ndarray) -> "ScaleEmbeddings":
        mask = np.asarray(mask)
        return ScaleEmbeddings(
            vectors=self.vectors[mask],
            clip_ids=self.clip_ids[mask],
            domains=self.domains[mask],
            sections=self.sections[mask],
            file_paths=self.file_paths[mask],
            file_names=self.file_names[mask],
            labels=self.labels[mask],
            segment_starts=self.segment_starts[mask],
            segment_ends=self.segment_ends[mask],
            scale=self.scale,
        )


def _checkpoint_sha256(metadata: object) -> str:
    for name in ("sha256", "sha256_hex", "checkpoint_sha256"):
        value = getattr(metadata, name, None)
        if value:
            return str(value)
    if isinstance(metadata, Mapping):
        for name in ("sha256", "checkpoint_sha256"):
            if metadata.get(name):
                return str(metadata[name])
    raise ValueError("Checkpoint metadata does not contain SHA256")


def _qualified_class_name(value: object) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _device_type(extractor: object) -> str:
    device = getattr(extractor, "device", None)
    if device is None:
        raise ValueError("Embedding extractor must expose its resolved device")
    resolved = getattr(device, "type", None)
    if resolved is None:
        resolved = str(device).split(":", 1)[0]
    resolved = str(resolved).strip().lower()
    if not resolved:
        raise ValueError("Embedding extractor device type cannot be empty")
    return resolved


def _embedding_extraction_config(
    audio_config: PannsAudioConfig,
    extractor: object,
    checkpoint_sha256: str,
) -> dict[str, object]:
    """Return every extraction choice that can change cached embeddings."""

    if not hasattr(extractor, "amp"):
        raise ValueError("Embedding extractor must expose whether AMP is enabled")
    model = getattr(extractor, "model", None)
    if model is None:
        raise ValueError("Embedding extractor must expose its model")
    frontend = getattr(model, "frontend", None)
    if frontend is None:
        raise ValueError("PANNs model must expose its audio frontend")

    extractor_checkpoint = getattr(extractor, "checkpoint_sha256", None)
    if (
        extractor_checkpoint is not None
        and str(extractor_checkpoint).lower() != checkpoint_sha256.lower()
    ):
        raise ValueError(
            "Extractor checkpoint SHA256 does not match checkpoint metadata: "
            f"{extractor_checkpoint} != {checkpoint_sha256}"
        )

    frontend_parameters = {
        name: getattr(frontend, name)
        for name in ("sample_rate", "window_size", "hop_size", "mel_bins", "amin")
        if hasattr(frontend, name)
    }
    return {
        **asdict(audio_config),
        "embedding_extraction_schema_version": EMBEDDING_EXTRACTION_SCHEMA_VERSION,
        "extractor": {
            "implementation": _qualified_class_name(extractor),
            "schema": str(getattr(extractor, "cache_schema", PANN_EXTRACTOR_SCHEMA)),
            "amp_enabled": bool(getattr(extractor, "amp")),
            "device_type": _device_type(extractor),
        },
        "model": {
            "implementation": _qualified_class_name(model),
            "schema": str(getattr(model, "cache_schema", PANN_MODEL_SCHEMA)),
            "embedding_dimension": 2_048,
        },
        "frontend": {
            "implementation": _qualified_class_name(frontend),
            "schema": str(getattr(frontend, "cache_schema", PANN_FRONTEND_SCHEMA)),
            "parameters": frontend_parameters,
        },
    }


def extract_and_cache_records(
    records: pd.DataFrame,
    dataset_key: str,
    machine: str,
    split: str,
    extractor: object,
    cache: object,
    checkpoint_metadata: object,
    audio_config: PannsAudioConfig,
    batch_size: int | str = "auto",
) -> list[object]:
    """Ensure per-clip local/global cache entries and return them in record order."""

    from .audio_io import load_clip_audio
    from .embedding_cache import CachedEmbeddings
    from .panns_model import extract_clip_embeddings

    audio_config.validate()
    checkpoint_sha = _checkpoint_sha256(checkpoint_metadata).lower()
    extraction_config = _embedding_extraction_config(
        audio_config,
        extractor,
        checkpoint_sha,
    )
    namespace = f"{dataset_key}/{machine}/{split}"
    cached_entries: list[object] = []

    try:
        from tqdm.auto import tqdm

        iterator: Iterable[tuple[int, pd.Series]] = tqdm(
            records.iterrows(),
            total=len(records),
            desc=f"PANNs {dataset_key}/{machine}/{split}",
            unit="clip",
        )
    except ImportError:
        iterator = records.iterrows()

    for _, row in iterator:
        audio_path = Path(str(row["file_path"]))
        key = cache.build_key(
            audio_path,
            checkpoint_sha,
            extraction_config,
            dataset_root=DATASETS_ROOT,
        )
        expected_metadata = {
            "cache_key": key,
            "checkpoint_sha256": checkpoint_sha,
            "clip_id": str(row["clip_id"]),
            "extraction_config": extraction_config,
        }
        entry = cache.load(key, namespace=namespace, expected_metadata=expected_metadata)
        if entry is None:
            waveform, local_segments = load_clip_audio(
                audio_path,
                sample_rate=audio_config.sample_rate,
                window_seconds=audio_config.local_window_seconds,
                hop_seconds=audio_config.local_hop_seconds,
            )
            local, global_embedding = extract_clip_embeddings(
                extractor,
                waveform,
                local_segments,
                batch_size=batch_size,
            )
            metadata = {
                **expected_metadata,
                "dataset": dataset_key,
                "machine_type": machine,
                "split": split,
                "domain": str(row["domain"]),
                "label": str(row["label"]),
                "section": str(row["section"]),
                "file_path": str(audio_path.resolve()),
                "file_name": audio_path.name,
                "extraction_config": extraction_config,
            }
            entry = CachedEmbeddings(
                local_embeddings=np.asarray(local, dtype=np.float32),
                global_embedding=np.asarray(global_embedding, dtype=np.float32),
                segment_starts=np.asarray(
                    [segment.start_seconds for segment in local_segments], dtype=np.float32
                ),
                segment_ends=np.asarray(
                    [segment.end_seconds for segment in local_segments], dtype=np.float32
                ),
                metadata=metadata,
            )
            cache.save(key, entry, namespace=namespace)
        cached_entries.append(entry)
    return cached_entries


def assemble_scale_embeddings(
    records: pd.DataFrame,
    entries: list[object],
    scale: str,
) -> ScaleEmbeddings:
    if len(records) != len(entries):
        raise ValueError("records and entries must have equal length")
    if scale not in {"local", "global"}:
        raise ValueError("scale must be local or global")

    vector_blocks: list[np.ndarray] = []
    metadata_blocks: dict[str, list[np.ndarray]] = {
        "clip_ids": [],
        "domains": [],
        "sections": [],
        "file_paths": [],
        "file_names": [],
        "labels": [],
        "segment_starts": [],
        "segment_ends": [],
    }
    for (_, row), entry in zip(records.iterrows(), entries):
        if scale == "local":
            vectors = np.asarray(entry.local_embeddings, dtype=np.float32)
            starts = np.asarray(entry.segment_starts, dtype=np.float32)
            ends = np.asarray(entry.segment_ends, dtype=np.float32)
        else:
            vectors = np.asarray(entry.global_embedding, dtype=np.float32).reshape(1, -1)
            starts = np.array([0.0], dtype=np.float32)
            duration = float(entry.metadata.get("duration_seconds", np.nan))
            if not np.isfinite(duration):
                duration = float(np.max(np.asarray(entry.segment_ends, dtype=np.float32)))
            ends = np.array([duration], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != 2048:
            raise ValueError(f"Expected {scale} PANNs vectors with dimension 2048, got {vectors.shape}")
        count = len(vectors)
        vector_blocks.append(vectors)
        scalar_values = {
            "clip_ids": str(row["clip_id"]),
            "domains": str(row["domain"]),
            "sections": str(row["section"]),
            "file_paths": str(row["file_path"]),
            "file_names": str(row["file_name"]),
            "labels": str(row["label"]),
        }
        for name, value in scalar_values.items():
            metadata_blocks[name].append(np.repeat(np.asarray(value), count))
        metadata_blocks["segment_starts"].append(starts)
        metadata_blocks["segment_ends"].append(ends)

    if not vector_blocks:
        raise ValueError("Cannot assemble an empty embedding set")
    return ScaleEmbeddings(
        vectors=np.concatenate(vector_blocks, axis=0).astype(np.float32),
        clip_ids=np.concatenate(metadata_blocks["clip_ids"]).astype(str),
        domains=np.concatenate(metadata_blocks["domains"]).astype(str),
        sections=np.concatenate(metadata_blocks["sections"]).astype(str),
        file_paths=np.concatenate(metadata_blocks["file_paths"]).astype(str),
        file_names=np.concatenate(metadata_blocks["file_names"]).astype(str),
        labels=np.concatenate(metadata_blocks["labels"]).astype(str),
        segment_starts=np.concatenate(metadata_blocks["segment_starts"]).astype(np.float32),
        segment_ends=np.concatenate(metadata_blocks["segment_ends"]).astype(np.float32),
        scale=scale,
    )


def load_machine_scales(
    train_records: pd.DataFrame,
    test_records: pd.DataFrame,
    dataset_key: str,
    machine: str,
    extractor: object,
    cache: object,
    checkpoint_metadata: object,
    audio_config: PannsAudioConfig,
    batch_size: int | str = "auto",
) -> dict[str, tuple[ScaleEmbeddings, ScaleEmbeddings]]:
    train_entries = extract_and_cache_records(
        train_records,
        "development" if dataset_key == "development" else "additional",
        machine,
        "train",
        extractor,
        cache,
        checkpoint_metadata,
        audio_config,
        batch_size,
    )
    test_entries = extract_and_cache_records(
        test_records,
        dataset_key,
        machine,
        "test",
        extractor,
        cache,
        checkpoint_metadata,
        audio_config,
        batch_size,
    )
    scales = {
        "local": (
            assemble_scale_embeddings(train_records, train_entries, "local"),
            assemble_scale_embeddings(test_records, test_entries, "local"),
        )
    }
    if audio_config.include_global:
        scales["global"] = (
            assemble_scale_embeddings(train_records, train_entries, "global"),
            assemble_scale_embeddings(test_records, test_entries, "global"),
        )
    return scales
