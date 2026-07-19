"""Atomic, content-addressed per-clip cache for raw PANNs embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


CACHE_SCHEMA_VERSION = 1


class CacheCorruptionError(RuntimeError):
    """Raised when a present embedding cache cannot be validated or decoded."""


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Value is not JSON serializable for a cache key: {type(value).__name__}")


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        _jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _source_descriptor(audio_path: str | Path, dataset_root: str | Path | None) -> dict[str, Any]:
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found for embedding cache: {path}")
    resolved = path.resolve()
    if dataset_root is not None:
        try:
            stable_path = resolved.relative_to(Path(dataset_root).resolve()).as_posix()
        except ValueError:
            stable_path = resolved.as_posix()
    else:
        stable_path = resolved.as_posix()
    stat = resolved.stat()
    return {
        "path": stable_path,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


@dataclass(frozen=True)
class CachedEmbeddings:
    """Raw local/global PANNs vectors and segment-level metadata for one clip."""

    local_embeddings: np.ndarray
    global_embedding: np.ndarray
    segment_starts: np.ndarray
    segment_ends: np.ndarray
    metadata: dict[str, Any]

    def validate(self) -> None:
        local = np.asarray(self.local_embeddings)
        global_embedding = np.asarray(self.global_embedding)
        starts = np.asarray(self.segment_starts)
        ends = np.asarray(self.segment_ends)
        if local.ndim != 2 or local.shape[1] != 2_048:
            raise ValueError(f"local_embeddings must have shape (segments, 2048), got {local.shape}")
        if global_embedding.ndim != 1 or global_embedding.shape[0] not in {0, 2_048}:
            raise ValueError(
                "global_embedding must have shape (2048,) or be empty, "
                f"got {global_embedding.shape}"
            )
        if starts.ndim != 1 or ends.ndim != 1 or len(starts) != len(local) or len(ends) != len(local):
            raise ValueError("segment_starts and segment_ends must match the local segment count")
        if np.any(ends < starts):
            raise ValueError("Each segment end must be greater than or equal to its start")
        for name, array in (
            ("local_embeddings", local),
            ("global_embedding", global_embedding),
            ("segment_starts", starts),
            ("segment_ends", ends),
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains NaN or infinite values")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")


class EmbeddingCache:
    """Store each clip independently so extraction can resume after interruption."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def build_key(
        self,
        audio_path: str | Path,
        checkpoint_sha256: str,
        extraction_config: Any,
        dataset_root: str | Path | None = None,
    ) -> str:
        checkpoint_sha256 = str(checkpoint_sha256).lower()
        if len(checkpoint_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in checkpoint_sha256
        ):
            raise ValueError("checkpoint_sha256 must be a 64-character hexadecimal digest")
        config_payload = _jsonable(extraction_config)
        if not isinstance(config_payload, dict) or not config_payload:
            raise ValueError("extraction_config must be a non-empty mapping or dataclass")
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "source": _source_descriptor(audio_path, dataset_root),
            "checkpoint_sha256": checkpoint_sha256,
            "extraction_config": config_payload,
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def path_for(self, key: str, namespace: str = "") -> Path:
        normalized_key = str(key).lower()
        if len(normalized_key) != 64 or any(
            character not in "0123456789abcdef" for character in normalized_key
        ):
            raise ValueError("Embedding cache key must be a SHA256 hexadecimal digest")
        base = self.root
        if namespace:
            namespace_path = Path(namespace)
            if namespace_path.is_absolute() or ".." in namespace_path.parts:
                raise ValueError("Cache namespace must be a safe relative path")
            base = base / namespace_path
        return base / normalized_key[:2] / f"{normalized_key}.npz"

    def load(
        self,
        key: str,
        namespace: str = "",
        expected_metadata: Mapping[str, Any] | None = None,
    ) -> CachedEmbeddings | None:
        path = self.path_for(key, namespace)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata_json"].item()))
                if metadata.get("cache_key") != key:
                    raise CacheCorruptionError(f"Cache key metadata mismatch in {path}")
                if int(metadata.get("cache_schema_version", -1)) != CACHE_SCHEMA_VERSION:
                    return None
                if expected_metadata is not None:
                    for field, expected in _jsonable(expected_metadata).items():
                        if metadata.get(field) != expected:
                            return None
                value = CachedEmbeddings(
                    local_embeddings=archive["local_embeddings"].astype(np.float32),
                    global_embedding=archive["global_embedding"].astype(np.float32),
                    segment_starts=archive["segment_starts"].astype(np.float32),
                    segment_ends=archive["segment_ends"].astype(np.float32),
                    metadata=metadata,
                )
            value.validate()
            return value
        except CacheCorruptionError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise CacheCorruptionError(f"Unable to read embedding cache {path}") from exc

    def save(
        self,
        key: str,
        value: CachedEmbeddings,
        namespace: str = "",
    ) -> Path:
        value.validate()
        path = self.path_for(key, namespace)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = _jsonable(value.metadata)
        metadata["cache_key"] = key
        metadata["cache_schema_version"] = CACHE_SCHEMA_VERSION
        metadata_json = _canonical_json(metadata)

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=f".{path.stem}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                np.savez_compressed(
                    temporary,
                    local_embeddings=np.asarray(value.local_embeddings, dtype=np.float16),
                    global_embedding=np.asarray(value.global_embedding, dtype=np.float16),
                    segment_starts=np.asarray(value.segment_starts, dtype=np.float32),
                    segment_ends=np.asarray(value.segment_ends, dtype=np.float32),
                    metadata_json=np.array(metadata_json),
                )
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, path)
            temporary_path = None
            return path
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def load_for_file(
        self,
        audio_path: str | Path,
        checkpoint_sha256: str,
        extraction_config: Any,
        namespace: str = "",
        dataset_root: str | Path | None = None,
    ) -> tuple[str, CachedEmbeddings | None]:
        key = self.build_key(
            audio_path,
            checkpoint_sha256,
            extraction_config,
            dataset_root=dataset_root,
        )
        return key, self.load(key, namespace=namespace)

    def save_for_file(
        self,
        audio_path: str | Path,
        checkpoint_sha256: str,
        extraction_config: Any,
        value: CachedEmbeddings,
        namespace: str = "",
        dataset_root: str | Path | None = None,
    ) -> tuple[str, Path]:
        source = _source_descriptor(audio_path, dataset_root)
        key = self.build_key(
            audio_path,
            checkpoint_sha256,
            extraction_config,
            dataset_root=dataset_root,
        )
        enriched = CachedEmbeddings(
            local_embeddings=value.local_embeddings,
            global_embedding=value.global_embedding,
            segment_starts=value.segment_starts,
            segment_ends=value.segment_ends,
            metadata=(
                value.metadata
                | {
                    "source": source,
                    "checkpoint_sha256": checkpoint_sha256.lower(),
                    "extraction_config": _jsonable(extraction_config),
                }
            ),
        )
        return key, self.save(key, enriched, namespace=namespace)
