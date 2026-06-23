"""Neural network architecture for multi-scale SEM quality regression.

The implementation keeps the original model concept intact:

1. split one SEM patch stack into one tensor per magnification,
2. process each magnification with an independent CNN encoder,
3. concatenate the resulting feature tensors along the channel axis,
4. regress a single quality score with a shared convolutional/dense head.

The default input shape intentionally preserves the legacy notebook layout
`(6, 1, H, W, C)` so that saved models from the original implementation can be
handled consistently. For new projects, `legacy_singleton_axis=False` can be used
to work with the simpler input layout `(6, H, W, C)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import tensorflow as tf
from tensorflow.keras import Model, layers


DEFAULT_SCALES = ("0200x", "0270x", "0540x", "0950x", "2650x", "5400x")


def build_scale_encoder(
    *,
    input_shape: tuple[int, int, int],
    name: str,
    filters: int = 64,
    blocks: int = 6,
    kernel_size: int = 3,
    pool_size: int = 2,
    dropout_rate: float = 0.1,
    leaky_relu_alpha: float = 0.1,
) -> Model:
    """Build one CNN encoder for a single SEM magnification.

    Parameters
    ----------
    input_shape:
        Shape of one grayscale SEM patch, usually `(512, 512, 1)`.
    name:
        Keras model name. The scale is typically encoded in the name.
    filters:
        Number of convolution filters per encoder block.
    blocks:
        Number of Conv-Pool blocks. The original model uses six blocks.
    kernel_size:
        Square convolution kernel size. The original model uses `3`.
    pool_size:
        Square max-pooling size. The original model uses `2`.
    dropout_rate:
        Dropout applied after all but the last encoder block.
    leaky_relu_alpha:
        Negative slope of the LeakyReLU activation.

    Returns
    -------
    tensorflow.keras.Model
        Encoder mapping one SEM patch to a compact feature tensor.
    """

    inputs = layers.Input(shape=input_shape, name=f"{name}_input")
    x = inputs

    for block_idx in range(blocks):
        block_name = f"{name}_block{block_idx + 1}"
        x = layers.Conv2D(
            filters=filters,
            kernel_size=(kernel_size, kernel_size),
            padding="same",
            name=f"{block_name}_conv",
        )(x)
        x = layers.LeakyReLU(alpha=leaky_relu_alpha, name=f"{block_name}_lrelu")(x)
        x = layers.MaxPooling2D(
            pool_size=(pool_size, pool_size),
            name=f"{block_name}_pool",
        )(x)

        # The original notebook used dropout after the first five blocks and no
        # dropout after the sixth block. The condition below generalizes this.
        if dropout_rate > 0 and block_idx < blocks - 1:
            x = layers.Dropout(dropout_rate, name=f"{block_name}_dropout")(x)

    return Model(inputs=inputs, outputs=x, name=name)


def build_sem_quality_model(
    *,
    scales: Sequence[str] = DEFAULT_SCALES,
    patch_size: int = 512,
    channels: int = 1,
    legacy_singleton_axis: bool = True,
    encoder_filters: int = 64,
    encoder_blocks: int = 6,
    kernel_size: int = 3,
    pool_size: int = 2,
    dropout_rate: float = 0.1,
    leaky_relu_alpha: float = 0.1,
    fusion_filters: Sequence[int] = (192, 96, 48),
    dense_units: Sequence[int] = (1536, 192, 48),
    output_activation: str = "sigmoid",
) -> Model:
    """Build the complete multi-scale SEM quality regression model.

    Parameters mirror the publication/default configuration. The model predicts
    one scalar material quality score per input stack.
    """

    scales = tuple(scales)
    if len(scales) < 1:
        raise ValueError("At least one scale must be provided.")

    single_patch_shape = (patch_size, patch_size, channels)
    if legacy_singleton_axis:
        model_input_shape = (len(scales), 1, patch_size, patch_size, channels)
        squeeze_axes = [1, 2]
    else:
        model_input_shape = (len(scales), patch_size, patch_size, channels)
        squeeze_axes = [1]

    inputs = layers.Input(shape=model_input_shape, name="sem_patch_stack")

    # Split the scale axis. The Lambda layer reproduces the tensor manipulation
    # used in the original notebook, while keeping the public implementation
    # explicit and documented.
    split_tensors = layers.Lambda(
        lambda tensor: tf.split(tensor, num_or_size_splits=len(scales), axis=1),
        name="split_scales",
    )(inputs)

    encoded_features = []
    for idx, scale in enumerate(scales):
        x_scale = layers.Lambda(
            lambda tensor, axes=squeeze_axes: tf.squeeze(tensor, axis=axes),
            name=f"squeeze_{scale}",
        )(split_tensors[idx])

        encoder = build_scale_encoder(
            input_shape=single_patch_shape,
            name=f"encoder_{scale}",
            filters=encoder_filters,
            blocks=encoder_blocks,
            kernel_size=kernel_size,
            pool_size=pool_size,
            dropout_rate=dropout_rate,
            leaky_relu_alpha=leaky_relu_alpha,
        )
        encoded_features.append(encoder(x_scale))

    x = layers.Concatenate(axis=-1, name="feature_fusion")(encoded_features)

    for layer_idx, filters in enumerate(fusion_filters):
        x = layers.Conv2D(
            filters=int(filters),
            kernel_size=(kernel_size, kernel_size),
            padding="same",
            name=f"fusion_conv{layer_idx + 1}",
        )(x)
        x = layers.LeakyReLU(
            alpha=leaky_relu_alpha,
            name=f"fusion_conv{layer_idx + 1}_lrelu",
        )(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"fusion_conv{layer_idx + 1}_dropout")(x)

    x = layers.Flatten(name="flatten")(x)
    for layer_idx, units in enumerate(dense_units):
        x = layers.Dense(
            units=int(units),
            activation="sigmoid",
            name=f"dense{layer_idx + 1}",
        )(x)

    outputs = layers.Dense(1, activation=output_activation, name="quality_score")(x)
    return Model(inputs=inputs, outputs=outputs, name="sem_quality_regression")


def compile_model(model: Model, learning_rate: float = 1.0e-4) -> Model:
    """Compile a SEM quality model with the original loss and metric setup."""

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def load_trained_model(model_path: str | Path, compile: bool = False) -> Model:
    """Load a trained Keras model from disk.

    Full `.h5` / `.keras` models saved from this repository should load directly.
    If you load a legacy notebook model containing Lambda layers, keep the same
    TensorFlow/Keras version as reported in `environment/conda-list-original.txt`.
    """

    return tf.keras.models.load_model(Path(model_path), compile=compile)
