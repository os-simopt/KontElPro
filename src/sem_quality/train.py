"""Training entry point for SEM quality regression."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sem_quality.config import ExperimentConfig, load_config
from sem_quality.data import MultiScaleSequence, load_label_csv, load_multiscale_dataset
from sem_quality.labels import DEFAULT_LABELS
from sem_quality.model import build_sem_quality_model, compile_model


def set_global_seed(seed: int) -> None:
    """Set NumPy and TensorFlow seeds for more reproducible experiments."""

    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_labels_for_config(config: ExperimentConfig) -> dict[str, float]:
    """Load labels from CSV if available, otherwise fall back to notebook labels."""

    if config.paths.label_csv is not None and config.paths.label_csv.exists():
        return load_label_csv(config.paths.label_csv)
    return DEFAULT_LABELS


def write_history_csv(history_rows: list[dict[str, float]], path: Path) -> None:
    """Write collected Keras history rows to a CSV file."""

    if not history_rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)


def train(config: ExperimentConfig) -> dict[str, float]:
    """Train the SEM quality model and return summary metrics."""

    set_global_seed(config.seed)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels_for_config(config)
    x_train, y_train, x_val, y_val = load_multiscale_dataset(
        image_dir=config.paths.image_dir,
        labels=labels,
        scales=config.data.scales,
        voltage=config.data.voltage,
        full_image_size=config.data.full_image_size,
        crop_height=config.data.crop_height,
        patch_size=config.data.patch_size,
        patch_stride=config.data.patch_stride,
        normalize=config.data.normalize,
        validation_modulo=config.data.validation_modulo,
        validation_remainder=config.data.validation_remainder,
        validation_fraction_within_selected_image=config.data.validation_fraction_within_selected_image,
        legacy_singleton_axis=config.model.legacy_singleton_axis,
    )

    model = build_sem_quality_model(
        scales=config.data.scales,
        patch_size=config.model.patch_size,
        channels=config.model.channels,
        legacy_singleton_axis=config.model.legacy_singleton_axis,
        encoder_filters=config.model.encoder_filters,
        encoder_blocks=config.model.encoder_blocks,
        kernel_size=config.model.kernel_size,
        pool_size=config.model.pool_size,
        dropout_rate=config.model.dropout_rate,
        leaky_relu_alpha=config.model.leaky_relu_alpha,
        fusion_filters=config.model.fusion_filters,
        dense_units=config.model.dense_units,
        output_activation=config.model.output_activation,
    )

    best_path = config.paths.output_dir / "best_model.keras"
    final_path = config.paths.output_dir / "final_model.keras"
    history_rows: list[dict[str, float]] = []
    best_val_rmse = float("inf")

    for learning_rate in config.training.learning_rates:
        compile_model(model, learning_rate=learning_rate)
        train_sequence = MultiScaleSequence(
            x_train,
            y_train,
            batch_size=config.training.batch_size,
            augment=config.training.augment,
            seed=config.seed,
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_rmse",
                mode="min",
                patience=config.training.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=best_path,
                monitor="val_rmse",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
        ]
        history = model.fit(
            train_sequence,
            validation_data=(x_val, y_val),
            epochs=config.training.epochs,
            callbacks=callbacks,
            verbose=1,
        )

        for epoch_idx in range(len(history.history["loss"])):
            row = {
                "learning_rate": learning_rate,
                "epoch": epoch_idx,
                "loss": float(history.history["loss"][epoch_idx]),
                "rmse": float(history.history["rmse"][epoch_idx]),
                "val_loss": float(history.history["val_loss"][epoch_idx]),
                "val_rmse": float(history.history["val_rmse"][epoch_idx]),
            }
            best_val_rmse = min(best_val_rmse, row["val_rmse"])
            history_rows.append(row)

    model.save(final_path)
    write_history_csv(history_rows, config.paths.output_dir / "history.csv")

    metrics = {
        "experiment_name": config.experiment_name,
        "train_samples": int(x_train.shape[0]),
        "validation_samples": int(x_val.shape[0]),
        "best_validation_rmse": float(best_val_rmse),
        "final_model_path": str(final_path),
        "best_model_path": str(best_path),
    }
    with (config.paths.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SEM quality regression model.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train(config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
