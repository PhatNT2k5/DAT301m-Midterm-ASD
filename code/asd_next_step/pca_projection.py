from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def _as_float_matrix(vectors: np.ndarray, *, name: str = "vectors") -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (n_samples, n_features), got {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows while leaving an all-zero row equal to zero."""

    if eps <= 0:
        raise ValueError("eps must be positive")
    array = _as_float_matrix(vectors)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / np.maximum(norms, eps)).astype(np.float32, copy=False)


class PCAProjection:
    """Machine-specific PCA fitted only on L2-normalized normal-train vectors.

    ``transform`` repeats the pre-PCA L2 normalization used during fitting.
    Passing ``post_l2=True`` additionally prepares the projected vectors for
    cosine kNN. Mahalanobis scoring should use the default unnormalized PCA
    output.
    """

    def __init__(self, requested_dim: int = 128, random_state: int = 42) -> None:
        if isinstance(requested_dim, bool) or int(requested_dim) != requested_dim or requested_dim <= 0:
            raise ValueError("requested_dim must be a positive integer")
        self.requested_dim = int(requested_dim)
        self.random_state = int(random_state)

    def fit(self, vectors: np.ndarray) -> "PCAProjection":
        array = _as_float_matrix(vectors)
        effective_dim = min(self.requested_dim, array.shape[0] - 1, array.shape[1])
        if effective_dim < 1:
            raise ValueError("PCA requires at least two samples and one feature")

        normalized = l2_normalize(array)
        self.model_ = PCA(
            n_components=effective_dim,
            svd_solver="auto",
            random_state=self.random_state,
        )
        self.model_.fit(normalized)
        self.effective_dim_ = int(effective_dim)
        self.n_features_in_ = int(array.shape[1])
        return self

    def transform(self, vectors: np.ndarray, *, post_l2: bool = False) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("PCAProjection must be fitted before transform")
        array = _as_float_matrix(vectors)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} input features, got {array.shape[1]}"
            )

        projected = self.model_.transform(l2_normalize(array)).astype(np.float32, copy=False)
        return l2_normalize(projected) if post_l2 else projected

    def fit_transform(self, vectors: np.ndarray, *, post_l2: bool = False) -> np.ndarray:
        return self.fit(vectors).transform(vectors, post_l2=post_l2)

