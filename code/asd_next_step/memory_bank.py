from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _as_vector_matrix(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"vectors must have shape (n_vectors, n_features), got {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("vectors must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("vectors contain non-finite values")
    return array


def _normal_label(value: Any) -> str:
    if isinstance(value, (int, np.integer, bool)):
        return "normal" if int(value) == 0 else "anomaly"
    text = str(value).strip().lower()
    if text in {"normal", "0", "false"}:
        return "normal"
    if text in {"anomaly", "anomalous", "1", "true"}:
        return "anomaly"
    return text


@dataclass(frozen=True)
class MemoryRecord:
    machine_type: str
    section: str
    domain: str
    clip_id: str
    segment_start: float
    segment_end: float
    representation_scale: str
    label: str = "normal"
    split: str = "train"
    supplemental: bool = False

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MemoryRecord":
        clip_id = value.get("clip_id", value.get("file_path"))
        if clip_id is None:
            raise ValueError("Memory metadata requires clip_id or file_path")
        return cls(
            machine_type=str(value.get("machine_type", value.get("machine", ""))),
            section=str(value.get("section", "section_00")),
            domain=str(value.get("domain", "")).strip().lower(),
            clip_id=str(clip_id),
            segment_start=float(value.get("segment_start", 0.0)),
            segment_end=float(value.get("segment_end", 0.0)),
            representation_scale=str(value.get("representation_scale", "local")),
            label=_normal_label(value.get("label", "normal")),
            split=str(value.get("split", "train")).strip().lower(),
            supplemental=bool(value.get("supplemental", False)),
        )


@dataclass(frozen=True)
class DomainScorePair:
    source: np.ndarray
    target: np.ndarray

    def __post_init__(self) -> None:
        source = np.asarray(self.source, dtype=np.float32)
        target = np.asarray(self.target, dtype=np.float32)
        if source.ndim != 1 or target.ndim != 1 or source.shape != target.shape:
            raise ValueError("source and target scores must be same-length one-dimensional arrays")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
            raise ValueError("domain scores contain non-finite values")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)

    def __len__(self) -> int:
        return int(self.source.shape[0])


class MemoryBank:
    """Embedding bank with clip-level provenance for leakage-safe scoring."""

    def __init__(
        self,
        vectors: np.ndarray,
        records: Sequence[MemoryRecord | Mapping[str, Any]] | Any,
        *,
        validate_normal_train: bool = True,
    ) -> None:
        self.vectors = _as_vector_matrix(vectors)
        if hasattr(records, "to_dict"):
            records = records.to_dict("records")
        parsed = tuple(
            record if isinstance(record, MemoryRecord) else MemoryRecord.from_mapping(record)
            for record in records
        )
        if len(parsed) != self.vectors.shape[0]:
            raise ValueError(
                f"Expected one metadata record per vector, got {len(parsed)} records for "
                f"{self.vectors.shape[0]} vectors"
            )
        if not parsed:
            raise ValueError("records must be non-empty")
        self.records = parsed
        if validate_normal_train:
            self._validate_training_records()

    @classmethod
    def from_arrays(
        cls,
        vectors: np.ndarray,
        *,
        clip_ids: Sequence[str],
        domains: str | Sequence[str],
        machine_type: str = "unknown",
        section: str = "section_00",
        segment_starts: Sequence[float] | None = None,
        segment_ends: Sequence[float] | None = None,
        representation_scale: str = "local",
        labels: str | Sequence[str] = "normal",
        splits: str | Sequence[str] = "train",
        supplemental: bool | Sequence[bool] = False,
        validate_normal_train: bool = True,
    ) -> "MemoryBank":
        array = _as_vector_matrix(vectors)
        count = array.shape[0]
        clips = np.asarray(clip_ids, dtype=object)
        if clips.shape != (count,):
            raise ValueError("clip_ids must have one value per vector")

        def broadcast(values: Any, *, name: str, dtype: Any = object) -> np.ndarray:
            if isinstance(values, str) or np.isscalar(values):
                return np.full(count, values, dtype=dtype)
            result = np.asarray(values, dtype=dtype)
            if result.shape != (count,):
                raise ValueError(f"{name} must have one value per vector")
            return result

        domain_values = broadcast(domains, name="domains")
        label_values = broadcast(labels, name="labels")
        split_values = broadcast(splits, name="splits")
        supplemental_values = broadcast(supplemental, name="supplemental", dtype=bool)
        starts = np.zeros(count, dtype=np.float64) if segment_starts is None else broadcast(
            segment_starts, name="segment_starts", dtype=np.float64
        )
        ends = np.zeros(count, dtype=np.float64) if segment_ends is None else broadcast(
            segment_ends, name="segment_ends", dtype=np.float64
        )
        records = [
            MemoryRecord(
                machine_type=str(machine_type),
                section=str(section),
                domain=str(domain_values[index]).strip().lower(),
                clip_id=str(clips[index]),
                segment_start=float(starts[index]),
                segment_end=float(ends[index]),
                representation_scale=str(representation_scale),
                label=_normal_label(label_values[index]),
                split=str(split_values[index]).strip().lower(),
                supplemental=bool(supplemental_values[index]),
            )
            for index in range(count)
        ]
        return cls(array, records, validate_normal_train=validate_normal_train)

    @property
    def clip_ids(self) -> np.ndarray:
        return np.asarray([record.clip_id for record in self.records], dtype=object)

    @property
    def domains(self) -> np.ndarray:
        return np.asarray([record.domain for record in self.records], dtype=object)

    @property
    def feature_dim(self) -> int:
        return int(self.vectors.shape[1])

    def _validate_training_records(self) -> None:
        for record in self.records:
            if _normal_label(record.label) != "normal":
                raise ValueError(f"Memory Bank cannot contain anomaly clip {record.clip_id}")
            split = record.split.strip().lower()
            if split not in {"train", "training"}:
                raise ValueError(f"Memory Bank can contain only training clips, got split={record.split!r}")
            if record.supplemental:
                raise ValueError("Supplemental clips are disabled in the primary Memory Bank")
            if record.domain not in {"source", "target"}:
                raise ValueError(f"Unsupported Memory Bank domain: {record.domain!r}")

    def subset(self, mask: np.ndarray | Sequence[bool]) -> "MemoryBank":
        indices = np.asarray(mask)
        if indices.dtype == bool:
            if indices.shape != (len(self.records),):
                raise ValueError("Boolean mask must have one value per vector")
            selected = np.flatnonzero(indices)
        else:
            selected = indices.astype(np.int64, copy=False).reshape(-1)
        if selected.size == 0:
            raise ValueError("A Memory Bank subset cannot be empty")
        return MemoryBank(
            self.vectors[selected],
            [self.records[int(index)] for index in selected],
            validate_normal_train=False,
        )

    def exclude_clip_ids(self, clip_ids: Sequence[str] | set[str]) -> "MemoryBank":
        excluded = {str(value) for value in clip_ids}
        return self.subset(~np.isin(self.clip_ids, list(excluded)))


@dataclass(frozen=True)
class DomainMemoryBanks:
    source: MemoryBank
    target: MemoryBank

    def __post_init__(self) -> None:
        if self.source.feature_dim != self.target.feature_dim:
            raise ValueError("Source and target Memory Banks must have the same feature dimension")
        if set(self.source.domains) != {"source"}:
            raise ValueError("source bank contains non-source records")
        if set(self.target.domains) != {"target"}:
            raise ValueError("target bank contains non-target records")

    @classmethod
    def from_bank(cls, bank: MemoryBank) -> "DomainMemoryBanks":
        source_mask = bank.domains == "source"
        target_mask = bank.domains == "target"
        if not np.any(source_mask) or not np.any(target_mask):
            raise ValueError("Both source and target records are required")
        return cls(source=bank.subset(source_mask), target=bank.subset(target_mask))

