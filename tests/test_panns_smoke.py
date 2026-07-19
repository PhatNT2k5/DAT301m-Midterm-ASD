from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from asd_next_step.audio_io import group_waveforms_by_length, segment_waveform
from asd_next_step.panns_model import (
    DEFAULT_CHECKPOINT_PATH,
    CheckpointManager,
    PannsEmbeddingExtractor,
)
from third_party.panns.models import LogMelSpectrogram


class _MeanEmbeddingModel(torch.nn.Module):
    def __init__(self, oom_above_one: bool = False) -> None:
        super().__init__()
        self.oom_above_one = oom_above_one

    def forward(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.oom_above_one and batch.shape[0] > 1:
            raise RuntimeError("CUDA out of memory in synthetic test")
        means = batch.mean(dim=1, keepdim=True)
        return {"embedding": means.repeat(1, 2_048)}


def _offline_extractor(oom_above_one: bool = False) -> PannsEmbeddingExtractor:
    extractor = PannsEmbeddingExtractor.__new__(PannsEmbeddingExtractor)
    extractor.device = torch.device("cpu")
    extractor.amp = False
    extractor.model = _MeanEmbeddingModel(oom_above_one=oom_above_one).eval()
    return extractor


def test_local_windows_cover_ten_and_twelve_seconds() -> None:
    ten_seconds = np.zeros(10 * 16_000, dtype=np.float32)
    twelve_seconds = np.zeros(12 * 16_000, dtype=np.float32)

    ten_segments = segment_waveform(ten_seconds)
    twelve_segments = segment_waveform(twelve_seconds)

    assert len(ten_segments) == 9
    assert len(twelve_segments) == 11
    assert ten_segments[-1].end_seconds == pytest.approx(10.0)
    assert twelve_segments[-1].end_seconds == pytest.approx(12.0)
    assert not ten_segments[-1].padded
    assert not twelve_segments[-1].padded


def test_fractional_tail_is_hop_aligned_and_padded() -> None:
    waveform = np.zeros(int(10.5 * 16_000), dtype=np.float32)
    segments = segment_waveform(waveform)

    assert len(segments) == 10
    assert segments[-1].start_seconds == pytest.approx(9.0)
    assert segments[-1].end_seconds == pytest.approx(10.5)
    assert segments[-1].padded
    assert segments[-1].waveform.shape == (32_000,)


def test_exact_length_grouping_preserves_original_indices() -> None:
    waveforms = [
        np.zeros(32_000, dtype=np.float32),
        np.zeros(160_000, dtype=np.float32),
        np.ones(32_000, dtype=np.float32),
    ]
    groups = group_waveforms_by_length(waveforms)

    assert sorted(groups) == [32_000, 160_000]
    assert [index for index, _ in groups[32_000]] == [0, 2]
    assert [index for index, _ in groups[160_000]] == [1]


def test_extractor_restores_order_across_exact_length_groups() -> None:
    extractor = _offline_extractor()
    waveforms = [
        np.full(320, 1.0, dtype=np.float32),
        np.full(480, 2.0, dtype=np.float32),
        np.full(320, 3.0, dtype=np.float32),
    ]

    embeddings = extractor.extract(waveforms, batch_size="auto")

    assert embeddings.shape == (3, 2_048)
    np.testing.assert_allclose(embeddings[:, 0], [1.0, 2.0, 3.0])


def test_auto_batch_retries_down_to_one_after_oom() -> None:
    extractor = _offline_extractor(oom_above_one=True)
    waveforms = [np.full(320, value, dtype=np.float32) for value in (1.0, 2.0, 3.0)]

    embeddings = extractor.extract(waveforms, batch_size="auto")

    np.testing.assert_allclose(embeddings[:, 0], [1.0, 2.0, 3.0])


def test_torch_stft_frontend_shape_finite_and_deterministic() -> None:
    frontend = LogMelSpectrogram().eval()
    waveform = torch.linspace(-0.2, 0.2, 32_000, dtype=torch.float32).repeat(2, 1)

    with torch.inference_mode():
        first = frontend(waveform)
        second = frontend(waveform)

    assert first.shape == (2, 1, 201, 64)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)


def test_checkpoint_manager_verifies_known_digest(tmp_path: Path) -> None:
    content = b"small deterministic checkpoint fixture"
    checkpoint = tmp_path / "fixture.pth"
    checkpoint.write_bytes(content)
    manager = CheckpointManager(
        checkpoint,
        url="https://example.invalid/fixture.pth",
        expected_md5=hashlib.md5(content).hexdigest(),
        expected_size=len(content),
    )

    metadata = manager.verify_path(checkpoint)

    assert metadata.md5 == hashlib.md5(content).hexdigest()
    assert metadata.sha256 == hashlib.sha256(content).hexdigest()
    assert metadata.size == len(content)


@pytest.mark.skipif(
    not DEFAULT_CHECKPOINT_PATH.is_file(),
    reason="Official Cnn14_16k checkpoint is not available locally",
)
def test_official_checkpoint_embedding_shape_and_eval_determinism() -> None:
    extractor = PannsEmbeddingExtractor(
        DEFAULT_CHECKPOINT_PATH,
        device="cuda" if torch.cuda.is_available() else "cpu",
        amp=False,
    )
    waveform = np.random.default_rng(42).normal(0.0, 0.01, 32_000).astype(np.float32)

    first = extractor.extract([waveform], batch_size=1)
    second = extractor.extract([waveform], batch_size=1)

    assert first.shape == (1, 2_048)
    assert np.isfinite(first).all()
    np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)
