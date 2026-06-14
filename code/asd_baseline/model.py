from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf


# Names of the bottleneck layers exposed by the autoencoder variants. Latent
# scoring backends look these up to build an encoder sub-model.
BOTTLENECK_LAYER_NAMES = ("bottleneck", "latent_grid")


def set_reproducible(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _optimizer(learning_rate: float, weight_decay: float = 0.0) -> tf.keras.optimizers.Optimizer:
    if weight_decay > 0 and hasattr(tf.keras.optimizers, "AdamW"):
        return tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=1.0,
        )
    return tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)


def _conv_bn_relu(x: tf.Tensor, filters: int, weight_decay: float) -> tf.Tensor:
    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=tf.keras.regularizers.l2(weight_decay) if weight_decay > 0 else None,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    return x


def _validate_input_shape(input_shape: tuple[int, int, int], downsample_factor: int) -> None:
    if len(input_shape) != 3:
        raise ValueError(f"Expected input_shape=(frames, bins, channels), got {input_shape}")
    frames, bins, channels = input_shape
    if channels < 1:
        raise ValueError("Input must contain at least one channel")
    if frames % downsample_factor != 0 or bins % downsample_factor != 0:
        raise ValueError(
            f"Input frames and bins must be divisible by {downsample_factor}; got {input_shape}. "
            "Use the default target_frames=320 and n_mels=128, or change the model variant."
        )


def build_lite_autoencoder(
    input_shape: tuple[int, int, int],
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    noise_std: float = 0.0,
) -> tf.keras.Model:
    """Small backward-compatible CAE for CPU-only smoke runs."""

    _validate_input_shape(input_shape, downsample_factor=8)
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.GaussianNoise(noise_std)(inputs) if noise_std > 0 else inputs

    x = _conv_bn_relu(x, 16, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)
    x = _conv_bn_relu(x, 32, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)
    x = _conv_bn_relu(x, 64, weight_decay)
    encoded = tf.keras.layers.MaxPooling2D(2, padding="same", name="latent_grid")(x)

    x = _conv_bn_relu(encoded, 64, weight_decay)
    x = tf.keras.layers.UpSampling2D(2)(x)
    x = _conv_bn_relu(x, 32, weight_decay)
    x = tf.keras.layers.UpSampling2D(2)(x)
    x = _conv_bn_relu(x, 16, weight_decay)
    x = tf.keras.layers.UpSampling2D(2)(x)
    outputs = tf.keras.layers.Conv2D(input_shape[-1], 1, padding="same", activation="linear")(x)

    model = tf.keras.Model(inputs, outputs, name="lite_logmel_mfcc_cae")
    model.compile(optimizer=_optimizer(learning_rate, weight_decay), loss="mse")
    return model


def build_regularized_autoencoder(
    input_shape: tuple[int, int, int],
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    noise_std: float = 0.03,
) -> tf.keras.Model:
    """Optimized CAE: stronger encoder plus tighter convolutional bottleneck.

    This model is intentionally more constrained than the original midterm CAE.
    The fourth pooling stage and 1x1 bottleneck reduce the chance of simply
    copying the input, while BatchNorm and LR scheduling improve convergence.
    """

    _validate_input_shape(input_shape, downsample_factor=16)
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.GaussianNoise(noise_std)(inputs) if noise_std > 0 else inputs

    # Encoder: 320x128 -> 160x64 -> 80x32 -> 40x16 -> 20x8
    x = _conv_bn_relu(x, 32, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)

    x = _conv_bn_relu(x, 64, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)

    x = _conv_bn_relu(x, 128, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)

    x = _conv_bn_relu(x, 128, weight_decay)
    x = tf.keras.layers.MaxPooling2D(2, padding="same")(x)

    encoded = tf.keras.layers.Conv2D(
        16,
        kernel_size=1,
        padding="same",
        activation="relu",
        name="bottleneck",
    )(x)

    # Decoder mirrors the encoder.
    x = tf.keras.layers.UpSampling2D(2)(encoded)
    x = _conv_bn_relu(x, 128, weight_decay)

    x = tf.keras.layers.UpSampling2D(2)(x)
    x = _conv_bn_relu(x, 128, weight_decay)

    x = tf.keras.layers.UpSampling2D(2)(x)
    x = _conv_bn_relu(x, 64, weight_decay)

    x = tf.keras.layers.UpSampling2D(2)(x)
    x = _conv_bn_relu(x, 32, weight_decay)

    outputs = tf.keras.layers.Conv2D(input_shape[-1], 1, padding="same", activation="linear")(x)

    model = tf.keras.Model(inputs, outputs, name="regularized_logmel_mfcc_cae")
    model.compile(optimizer=_optimizer(learning_rate, weight_decay), loss="mse")
    return model


def build_autoencoder(
    input_shape: tuple[int, int, int],
    learning_rate: float = 1e-3,
    variant: str = "regularized",
    weight_decay: float = 1e-5,
    noise_std: float = 0.03,
) -> tf.keras.Model:
    if variant == "regularized":
        return build_regularized_autoencoder(
            input_shape=input_shape,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            noise_std=noise_std,
        )
    if variant == "lite":
        return build_lite_autoencoder(
            input_shape=input_shape,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            noise_std=noise_std,
        )
    raise ValueError("variant must be either 'regularized' or 'lite'")
