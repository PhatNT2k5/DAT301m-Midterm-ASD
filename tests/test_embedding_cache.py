from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from asd_next_step.embedding_cache import CachedEmbeddings, EmbeddingCache
from asd_next_step.config import PannsAudioConfig
from asd_next_step.embeddings import (
    EMBEDDING_EXTRACTION_SCHEMA_VERSION,
    _embedding_extraction_config,
)


CHECKPOINT_SHA256 = "a" * 64


class _SyntheticFrontend:
    sample_rate = 16_000
    window_size = 512
    hop_size = 160
    mel_bins = 64
    amin = 1e-10


class _AlternateFrontend(_SyntheticFrontend):
    pass


class _SyntheticModel:
    def __init__(self, frontend: object | None = None) -> None:
        self.frontend = frontend or _SyntheticFrontend()


class _AlternateModel(_SyntheticModel):
    pass


class _SyntheticExtractor:
    def __init__(
        self,
        *,
        device_type: str = "cpu",
        amp: bool = False,
        model: object | None = None,
        checkpoint_sha256: str = CHECKPOINT_SHA256,
    ) -> None:
        self.device = SimpleNamespace(type=device_type)
        self.amp = amp
        self.model = model or _SyntheticModel()
        self.checkpoint_sha256 = checkpoint_sha256


class _AlternateExtractor(_SyntheticExtractor):
    pass


def _cached_value() -> CachedEmbeddings:
    return CachedEmbeddings(
        local_embeddings=np.arange(2 * 2_048, dtype=np.float32).reshape(2, 2_048) / 100.0,
        global_embedding=np.arange(2_048, dtype=np.float32) / 100.0,
        segment_starts=np.array([0.0, 1.0], dtype=np.float32),
        segment_ends=np.array([2.0, 3.0], dtype=np.float32),
        metadata={"machine_type": "fan", "representation_mode": "local_global"},
    )


def test_cache_key_tracks_file_stat_checkpoint_and_full_config(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"first")
    cache = EmbeddingCache(tmp_path / "cache")
    config = {"sample_rate": 16_000, "window": 2.0, "hop": 1.0, "global": True}

    first = cache.build_key(audio, CHECKPOINT_SHA256, config, dataset_root=tmp_path)
    changed_config = cache.build_key(
        audio,
        CHECKPOINT_SHA256,
        config | {"hop": 0.5},
        dataset_root=tmp_path,
    )
    audio.write_bytes(b"second-and-longer")
    changed_file = cache.build_key(audio, CHECKPOINT_SHA256, config, dataset_root=tmp_path)

    assert first != changed_config
    assert first != changed_file


def test_cache_round_trip_is_atomic_float16_on_disk_and_float32_in_memory(
    tmp_path: Path,
) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    key = "b" * 64
    value = _cached_value()

    path = cache.save(key, value, namespace="development/fan")
    loaded = cache.load(key, namespace="development/fan")

    assert loaded is not None
    assert loaded.local_embeddings.dtype == np.float32
    assert loaded.global_embedding.dtype == np.float32
    np.testing.assert_allclose(
        loaded.local_embeddings,
        value.local_embeddings.astype(np.float16).astype(np.float32),
    )
    np.testing.assert_allclose(
        loaded.global_embedding,
        value.global_embedding.astype(np.float16).astype(np.float32),
    )
    with np.load(path, allow_pickle=False) as archive:
        assert archive["local_embeddings"].dtype == np.float16
        assert archive["global_embedding"].dtype == np.float16
    assert not list(path.parent.glob("*.part"))


def test_expected_metadata_mismatch_is_a_cache_miss(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    key = "c" * 64
    cache.save(key, _cached_value())

    assert cache.load(key, expected_metadata={"machine_type": "fan"}) is not None
    assert cache.load(key, expected_metadata={"machine_type": "valve"}) is None


def test_embedding_cache_key_separates_extractor_execution_contexts(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"synthetic audio bytes")
    cache = EmbeddingCache(tmp_path / "cache")
    audio_config = PannsAudioConfig()

    extractors = (
        _SyntheticExtractor(device_type="cpu", amp=False),
        _SyntheticExtractor(device_type="cuda", amp=False),
        _SyntheticExtractor(device_type="cuda", amp=True),
        _SyntheticExtractor(model=_AlternateModel()),
        _SyntheticExtractor(model=_SyntheticModel(frontend=_AlternateFrontend())),
        _AlternateExtractor(),
    )
    configs = [
        _embedding_extraction_config(audio_config, extractor, CHECKPOINT_SHA256)
        for extractor in extractors
    ]
    keys = {
        cache.build_key(audio, CHECKPOINT_SHA256, config, dataset_root=tmp_path)
        for config in configs
    }

    assert len(keys) == len(extractors)
    base = configs[0]
    assert base["embedding_extraction_schema_version"] == EMBEDDING_EXTRACTION_SCHEMA_VERSION
    assert base["extractor"]["device_type"] == "cpu"
    assert base["extractor"]["amp_enabled"] is False
    assert base["extractor"]["implementation"].endswith("._SyntheticExtractor")
    assert base["model"]["implementation"].endswith("._SyntheticModel")
    assert base["frontend"]["implementation"].endswith("._SyntheticFrontend")
    assert base["frontend"]["parameters"] == {
        "sample_rate": 16_000,
        "window_size": 512,
        "hop_size": 160,
        "mel_bins": 64,
        "amin": 1e-10,
    }


def test_embedding_extraction_config_rejects_checkpoint_provenance_mismatch() -> None:
    extractor = _SyntheticExtractor(checkpoint_sha256="b" * 64)

    with pytest.raises(ValueError, match="checkpoint SHA256"):
        _embedding_extraction_config(PannsAudioConfig(), extractor, CHECKPOINT_SHA256)
