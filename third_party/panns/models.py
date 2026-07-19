"""Minimal PANNs Cnn14_16k implementation.

The convolutional architecture and initialization code are adapted from the
official PANNs repository.  The original project uses ``torchlibrosa`` for its
frozen spectrogram frontend.  This vendored subset implements the equivalent
power spectrogram and Slaney mel projection with current PyTorch primitives so
the inference pipeline does not need to pin or downgrade PyTorch.

Upstream source:
https://github.com/qiuqiangkong/audioset_tagging_cnn
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_layer(layer: nn.Module) -> None:
    """Initialize a linear or convolutional layer as in official PANNs."""

    nn.init.xavier_uniform_(layer.weight)
    bias = getattr(layer, "bias", None)
    if bias is not None:
        bias.data.fill_(0.0)


def init_bn(batch_norm: nn.Module) -> None:
    """Initialize a batch-normalization layer as in official PANNs."""

    batch_norm.bias.data.fill_(0.0)
    batch_norm.weight.data.fill_(1.0)


def _hz_to_slaney_mel(frequencies: np.ndarray) -> np.ndarray:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (frequencies - f_min) / f_sp
    min_log_hz = 1_000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_region = frequencies >= min_log_hz
    mels[log_region] = min_log_mel + np.log(
        frequencies[log_region] / min_log_hz
    ) / logstep
    return mels


def _slaney_mel_to_hz(mels: np.ndarray) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    frequencies = f_min + f_sp * mels
    min_log_hz = 1_000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_region = mels >= min_log_mel
    frequencies[log_region] = min_log_hz * np.exp(
        logstep * (mels[log_region] - min_log_mel)
    )
    return frequencies


def _slaney_mel_filter(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Build the same area-normalized Slaney triangles used by librosa."""

    fft_frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mel_edges = np.linspace(
        _hz_to_slaney_mel(np.array([fmin]))[0],
        _hz_to_slaney_mel(np.array([fmax]))[0],
        n_mels + 2,
    )
    frequencies = _slaney_mel_to_hz(mel_edges)
    edge_differences = np.diff(frequencies)
    ramps = np.subtract.outer(frequencies, fft_frequencies)
    weights = np.zeros((n_mels, len(fft_frequencies)), dtype=np.float64)
    for index in range(n_mels):
        lower = -ramps[index] / edge_differences[index]
        upper = ramps[index + 2] / edge_differences[index + 1]
        weights[index] = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (frequencies[2 : n_mels + 2] - frequencies[:n_mels]))[:, None]
    return weights.astype(np.float32, copy=False)


class LogMelSpectrogram(nn.Module):
    """Frozen 16 kHz PANNs frontend implemented with ``torch.stft``.

    The output shape is ``(batch, 1, frames, mel_bins)`` and values are power
    mel spectrograms converted to decibels with ``ref=1`` and ``amin=1e-10``.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        window_size: int = 512,
        hop_size: int = 160,
        mel_bins: int = 64,
        fmin: float = 50.0,
        fmax: float = 8_000.0,
        amin: float = 1e-10,
    ) -> None:
        super().__init__()
        if sample_rate != 16_000:
            raise ValueError("Cnn14_16k requires sample_rate=16000")
        if window_size != 512 or hop_size != 160:
            raise ValueError("Cnn14_16k requires window_size=512 and hop_size=160")
        if mel_bins != 64 or float(fmin) != 50.0 or float(fmax) != 8_000.0:
            raise ValueError("Cnn14_16k requires 64 mel bins spanning 50-8000 Hz")

        mel_filter = _slaney_mel_filter(
            sample_rate=sample_rate,
            n_fft=window_size,
            n_mels=mel_bins,
            fmin=fmin,
            fmax=fmax,
        ).T
        self.sample_rate = int(sample_rate)
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.mel_bins = int(mel_bins)
        self.amin = float(amin)
        self.register_buffer(
            "window",
            torch.hann_window(window_size, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "mel_filter",
            torch.from_numpy(np.ascontiguousarray(mel_filter)),
            persistent=False,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 2:
            raise ValueError(
                f"Expected waveform tensor with shape (batch, samples), got {tuple(waveform.shape)}"
            )
        if waveform.shape[1] == 0:
            raise ValueError("Waveforms must contain at least one sample")

        # Reflect padding used by the official frontend requires more than
        # n_fft // 2 samples.  Real DCASE clips and 2 s windows are much longer,
        # but padding here keeps diagnostics on short synthetic inputs safe.
        minimum_samples = self.window_size // 2 + 1
        if waveform.shape[1] < minimum_samples:
            waveform = F.pad(waveform, (0, minimum_samples - waveform.shape[1]))

        # Keep frontend math in float32 even under CUDA autocast.  This matches
        # torchlibrosa's frozen transform and avoids half-precision STFT issues.
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform_f32 = waveform.float()
            spectrum = torch.stft(
                waveform_f32,
                n_fft=self.window_size,
                hop_length=self.hop_size,
                win_length=self.window_size,
                window=self.window.float(),
                center=True,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            power = spectrum.abs().square().transpose(1, 2)
            mel = torch.matmul(power, self.mel_filter.float())
            log_mel = 10.0 * torch.log10(torch.clamp(mel, min=self.amin))
        return log_mel.unsqueeze(1)


class ConvBlock(nn.Module):
    """Two-convolution PANNs block with selectable pooling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self) -> None:
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(
        self,
        inputs: torch.Tensor,
        pool_size: tuple[int, int] = (2, 2),
        pool_type: str = "avg",
    ) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(inputs)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg+max":
            return F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(
                x, kernel_size=pool_size
            )
        raise ValueError(f"Unknown pool type: {pool_type}")


class Cnn14_16k(nn.Module):
    """Official PANNs Cnn14_16k backbone with a 2048-dimensional embedding."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        window_size: int = 512,
        hop_size: int = 160,
        mel_bins: int = 64,
        fmin: int = 50,
        fmax: int = 8_000,
        classes_num: int = 527,
        **_: Any,
    ) -> None:
        super().__init__()
        self.frontend = LogMelSpectrogram(
            sample_rate=sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
        )
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock(in_channels=64, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)
        self.init_weight()

    def init_weight(self) -> None:
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(
        self,
        inputs: torch.Tensor,
        mixup_lambda: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if mixup_lambda is not None:
            raise ValueError("The frozen inference model does not support mixup")

        x = self.frontend(inputs)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)

        x_max, _ = torch.max(x, dim=2)
        x_mean = torch.mean(x, dim=2)
        x = x_max + x_mean
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}
