"""Latent-distance anomaly scoring backends.

The reconstruction-error baseline assigns an anomaly score from how badly an
autoencoder reconstructs an input. On DCASE-style data the autoencoder tends to
reconstruct anomalies almost as well as normals, so reconstruction error barely
separates the two classes.

This module keeps the trained convolutional autoencoder but uses it only as a
feature extractor: it reads the bottleneck latent of each patch and scores a
patch by its distance to the distribution of *normal* training latents. Two
backends are provided:

* ``MahalanobisScorer`` - squared Mahalanobis distance with Ledoit-Wolf
  shrinkage so the precision matrix is always well conditioned.
* ``KNNScorer`` - mean distance to the ``k`` nearest normal training latents
  after per-dimension standardization, which is robust when the normal
  reference set is small (e.g. scarce target-domain clips).

Per-clip scores are aggregated from per-patch distances with a top-k pooling so
that a short anomalous segment is not diluted by the rest of the clip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Keep CLI parsing and dataset-only commands independent from TensorFlow.  The
# model module defines the same stable public layer names, but importing it here
# eagerly initialized TensorFlow even for ``train_evaluate.py --help``.
BOTTLENECK_LAYER_NAMES = ("bottleneck", "latent_grid")


def build_encoder(model: Any, latent_pool: str = "flatten") -> Any:
    """Return a sub-model that maps the AE input to a flat latent vector.

    Args:
        model: A trained autoencoder produced by ``build_autoencoder``.
        latent_pool: ``"flatten"`` keeps the full bottleneck grid, ``"gap"``
            applies global average pooling for a compact, robust descriptor.
    """

    import tensorflow as tf

    bottleneck = None
    for name in BOTTLENECK_LAYER_NAMES:
        try:
            bottleneck = model.get_layer(name)
            break
        except ValueError:
            continue
    if bottleneck is None:
        raise ValueError(
            f"Could not find a bottleneck layer; expected one of {BOTTLENECK_LAYER_NAMES}"
        )

    latent = bottleneck.output
    if latent_pool == "gap":
        latent = tf.keras.layers.GlobalAveragePooling2D(name="latent_gap")(latent)
    elif latent_pool == "flatten":
        latent = tf.keras.layers.Flatten(name="latent_flat")(latent)
    else:
        raise ValueError(f"Unknown latent_pool: {latent_pool}")

    return tf.keras.Model(model.input, latent, name="latent_encoder")


def extract_latents(encoder: Any, x_flat: np.ndarray, batch_size: int) -> np.ndarray:
    """Run the encoder over a flat batch of patches/clips.

    Args:
        encoder: Sub-model returned by :func:`build_encoder`.
        x_flat: Array with shape ``(M, T, F, C)``.
        batch_size: Prediction batch size.

    Returns:
        Float32 array with shape ``(M, D)``.
    """

    if x_flat.ndim != 4:
        raise ValueError(f"Expected (M, T, F, C) tensor, got {x_flat.shape}")
    latents = encoder.predict(x_flat, batch_size=batch_size, verbose=0)
    return np.asarray(latents, dtype=np.float32)


class MahalanobisScorer:
    """Squared Mahalanobis distance to the normal-latent distribution."""

    def __init__(self, cov_method: str = "ledoit_wolf") -> None:
        if cov_method not in {"ledoit_wolf", "empirical"}:
            raise ValueError("cov_method must be 'ledoit_wolf' or 'empirical'")
        self.cov_method = cov_method
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    def fit(self, latents: np.ndarray) -> "MahalanobisScorer":
        if latents.ndim != 2:
            raise ValueError(f"Expected (N, D) latents, got {latents.shape}")
        x = latents.astype(np.float64)
        self.mean_ = x.mean(axis=0)

        if self.cov_method == "ledoit_wolf":
            from sklearn.covariance import LedoitWolf

            estimator = LedoitWolf().fit(x)
            self.precision_ = estimator.precision_.astype(np.float64)
        else:
            from sklearn.covariance import EmpiricalCovariance

            estimator = EmpiricalCovariance(assume_centered=False).fit(x)
            # Guard against singular matrices with a small diagonal jitter.
            cov = estimator.covariance_ + 1e-6 * np.eye(x.shape[1])
            self.precision_ = np.linalg.inv(cov)
        return self

    def score(self, latents: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisScorer must be fitted before scoring")
        diff = latents.astype(np.float64) - self.mean_
        # Squared Mahalanobis distance: sum over D of (diff @ precision) * diff.
        dist = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
        return np.maximum(dist, 0.0).astype(np.float32)

    def save(self, path: Path) -> None:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("Cannot save an unfitted MahalanobisScorer")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            backend=np.array("mahalanobis"),
            cov_method=np.array(self.cov_method),
            mean=self.mean_,
            precision=self.precision_,
        )


class KNNScorer:
    """Mean distance to the ``k`` nearest normal-latent neighbours."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self._nn: Any | None = None

    def fit(self, latents: np.ndarray) -> "KNNScorer":
        if latents.ndim != 2:
            raise ValueError(f"Expected (N, D) latents, got {latents.shape}")
        from sklearn.neighbors import NearestNeighbors

        self.mean_ = latents.mean(axis=0).astype(np.float32)
        self.std_ = (latents.std(axis=0) + 1e-6).astype(np.float32)
        z = (latents - self.mean_) / self.std_
        k = min(self.k, z.shape[0])
        self._nn = NearestNeighbors(n_neighbors=k).fit(z)
        self.k = k
        return self

    def score(self, latents: np.ndarray) -> np.ndarray:
        if self._nn is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("KNNScorer must be fitted before scoring")
        z = (latents.astype(np.float32) - self.mean_) / self.std_
        distances, _ = self._nn.kneighbors(z, n_neighbors=self.k)
        return distances.mean(axis=1).astype(np.float32)

    def save(self, path: Path) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot save an unfitted KNNScorer")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Store the standardized reference so the scorer can be rebuilt offline.
        reference = np.asarray(self._nn._fit_X, dtype=np.float32) if self._nn is not None else np.empty((0, 0))
        np.savez_compressed(
            path,
            backend=np.array("knn"),
            k=np.array(self.k),
            mean=self.mean_,
            std=self.std_,
            reference=reference,
        )


def aggregate_topk(patch_dist: np.ndarray, top_k_ratio: float) -> np.ndarray:
    """Aggregate per-patch distances ``(N, P)`` into per-clip scores ``(N,)``.

    The largest ``top_k_ratio`` fraction of patch distances are averaged so a
    short anomalous segment dominates the clip score instead of being diluted.
    """

    if patch_dist.ndim != 2:
        raise ValueError(f"Expected (N, P) distance matrix, got {patch_dist.shape}")
    if not 0.0 < top_k_ratio <= 1.0:
        raise ValueError("top_k_ratio must be in (0, 1]")
    k = max(1, int(np.ceil(patch_dist.shape[1] * top_k_ratio)))
    topk = np.sort(patch_dist, axis=1)[:, -k:]
    return np.mean(topk, axis=1).astype(np.float32)


def build_scorer(backend: str, knn_k: int = 5, cov_method: str = "ledoit_wolf") -> MahalanobisScorer | KNNScorer:
    if backend == "mahalanobis":
        return MahalanobisScorer(cov_method=cov_method)
    if backend == "knn":
        return KNNScorer(k=knn_k)
    raise ValueError(f"Unknown latent scoring backend: {backend}")
