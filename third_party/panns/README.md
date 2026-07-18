# Minimal PANNs Cnn14_16k vendor

This directory contains the minimal Cnn14_16k architecture needed to load the
official AudioSet checkpoint from the PANNs project:

https://github.com/qiuqiangkong/audioset_tagging_cnn

The convolutional network is adapted from the upstream MIT-licensed source.
The spectrogram frontend was replaced with an equivalent implementation based
on `torch.stft` and a Slaney mel filter so this project does not require
`torchlibrosa` or a different PyTorch build. Training-only SpecAugment and
mixup utilities are intentionally omitted because the network is used only as
a frozen feature extractor.

The original license is preserved in `LICENSE.MIT`.
