"""Evaluation utilities for trained SEM quality regression models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sem_quality.config import load_config
from sem_quality.data import load_label_csv, load_multiscale_dataset
from sem_quality.labels import DEFAULT_LABELS
from sem_quality.model import load_trained_model


def evaluate(config_path: str | Path, model_path: str | Path | None = None) -> dict[str, float]:
    """Evaluate a trained model on the validation split defined by a config."""

    config = load_config(config_path)
    labels = load_label_csv(config.paths.label_csv) if config.paths.label_csv else DEFAULT_LABELS
    _, _, x_val, y_val = load_multiscale_dataset(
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

    model_path = Path(
        model_path or config.paths.model_path or config.paths.output_dir / "final_model.keras"
    )
    model = load_trained_model(model_path, compile=False)
    predictions = model.predict(x_val, verbose=0)

    mse = float(np.mean((predictions - y_val) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(predictions - y_val)))

    metrics = {
        "model_path": str(model_path),
        "samples": int(x_val.shape[0]),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SEM quality model.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    metrics = evaluate(args.config, args.model)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
