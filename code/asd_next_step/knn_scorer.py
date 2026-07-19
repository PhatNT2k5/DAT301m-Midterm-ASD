from __future__ import annotations

from typing import Sequence

import numpy as np

from .memory_bank import DomainMemoryBanks, DomainScorePair, MemoryBank
from .pca_projection import l2_normalize


def _matrix(vectors: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _clip_ids(values: Sequence[str] | np.ndarray | None, count: int, *, name: str) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=object)
    if array.shape != (count,):
        raise ValueError(f"{name} must have one value per vector")
    return array.astype(str)


class CosineKNNScorer:
    """Cosine kNN distance against separate source and target normal banks."""

    def __init__(self, k: int = 5, chunk_size: int = 1024) -> None:
        if isinstance(k, bool) or int(k) != k or k <= 0:
            raise ValueError("k must be a positive integer")
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.k = int(k)
        self.chunk_size = int(chunk_size)

    def fit(
        self,
        source_vectors: np.ndarray | MemoryBank,
        target_vectors: np.ndarray | MemoryBank,
        *,
        source_clip_ids: Sequence[str] | np.ndarray | None = None,
        target_clip_ids: Sequence[str] | np.ndarray | None = None,
    ) -> "CosineKNNScorer":
        if isinstance(source_vectors, MemoryBank):
            if source_clip_ids is not None:
                raise ValueError("source_clip_ids must not be repeated when passing a MemoryBank")
            source_clip_ids = source_vectors.clip_ids
            source_array = source_vectors.vectors
        else:
            source_array = source_vectors
        if isinstance(target_vectors, MemoryBank):
            if target_clip_ids is not None:
                raise ValueError("target_clip_ids must not be repeated when passing a MemoryBank")
            target_clip_ids = target_vectors.clip_ids
            target_array = target_vectors.vectors
        else:
            target_array = target_vectors

        source = _matrix(source_array, name="source_vectors")
        target = _matrix(target_array, name="target_vectors")
        if source.shape[1] != target.shape[1]:
            raise ValueError("Source and target banks must have the same feature dimension")

        self.source_vectors_ = l2_normalize(source)
        self.target_vectors_ = l2_normalize(target)
        self.source_clip_ids_ = _clip_ids(
            source_clip_ids, source.shape[0], name="source_clip_ids"
        )
        self.target_clip_ids_ = _clip_ids(
            target_clip_ids, target.shape[0], name="target_clip_ids"
        )
        self.n_features_in_ = int(source.shape[1])
        return self

    def fit_banks(self, banks: DomainMemoryBanks) -> "CosineKNNScorer":
        return self.fit(banks.source, banks.target)

    def score(
        self,
        vectors: np.ndarray,
        *,
        query_clip_ids: Sequence[str] | np.ndarray | None = None,
        exclude_same_clip: bool = True,
    ) -> DomainScorePair:
        self._check_fitted()
        queries = _matrix(vectors, name="vectors")
        if queries.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {queries.shape[1]}")
        query_ids = _clip_ids(query_clip_ids, queries.shape[0], name="query_clip_ids")
        normalized = l2_normalize(queries)
        source_scores = self._score_bank(
            normalized,
            self.source_vectors_,
            query_ids=query_ids,
            bank_ids=self.source_clip_ids_,
            exclude_same_clip=exclude_same_clip,
        )
        target_scores = self._score_bank(
            normalized,
            self.target_vectors_,
            query_ids=query_ids,
            bank_ids=self.target_clip_ids_,
            exclude_same_clip=exclude_same_clip,
        )
        return DomainScorePair(source=source_scores, target=target_scores)

    def _check_fitted(self) -> None:
        if not hasattr(self, "source_vectors_"):
            raise RuntimeError("CosineKNNScorer must be fitted before scoring")

    def _score_bank(
        self,
        queries: np.ndarray,
        bank: np.ndarray,
        *,
        query_ids: np.ndarray | None,
        bank_ids: np.ndarray | None,
        exclude_same_clip: bool,
    ) -> np.ndarray:
        should_exclude = exclude_same_clip and query_ids is not None
        if should_exclude and bank_ids is None:
            raise ValueError("Bank clip IDs are required for same-clip exclusion")

        if should_exclude:
            result = np.empty(queries.shape[0], dtype=np.float32)
            for index, query in enumerate(queries):
                candidate_mask = bank_ids != query_ids[index]
                candidate_count = int(np.sum(candidate_mask))
                if candidate_count == 0:
                    raise ValueError(
                        f"No candidates remain after excluding clip_id={query_ids[index]!r}"
                    )
                distances = 1.0 - np.clip(bank[candidate_mask] @ query, -1.0, 1.0)
                neighbor_count = min(self.k, candidate_count)
                nearest = np.partition(distances, neighbor_count - 1)[:neighbor_count]
                result[index] = float(np.mean(nearest))
            return result

        neighbor_count = min(self.k, bank.shape[0])
        result = np.empty(queries.shape[0], dtype=np.float32)
        for start in range(0, queries.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, queries.shape[0])
            distances = 1.0 - np.clip(queries[start:end] @ bank.T, -1.0, 1.0)
            nearest = np.partition(distances, neighbor_count - 1, axis=1)[:, :neighbor_count]
            result[start:end] = np.mean(nearest, axis=1, dtype=np.float64).astype(np.float32)
        return result


def score_cosine_knn(
    query_vectors: np.ndarray,
    source_bank: MemoryBank,
    target_bank: MemoryBank,
    *,
    k: int = 5,
    query_clip_ids: Sequence[str] | np.ndarray | None = None,
    exclude_same_clip: bool = True,
) -> DomainScorePair:
    """Functional wrapper around :class:`CosineKNNScorer`."""

    return (
        CosineKNNScorer(k=k)
        .fit(source_bank, target_bank)
        .score(
            query_vectors,
            query_clip_ids=query_clip_ids,
            exclude_same_clip=exclude_same_clip,
        )
    )

