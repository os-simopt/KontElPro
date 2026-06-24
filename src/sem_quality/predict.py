"""Prediction entry point for SEM quality regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sem_quality.config import load_config
from sem_quality.data import prepare_prediction_stack
from sem_quality.model import load_trained_model


def predict_from_images(
    *,
    model_path: str | Path,
    image_paths: list[str | Path],
    config_path: str | Path,
) -> dict[str, object]:
    """Predict a quality score from one set of multi-scale SEM images."""

    config = load_config(config_path)
    if len(image_paths) != len(config.data.scales):
        raise ValueError(
            f"Expected {len(config.data.scales)} images in scale order {config.data.scales}, "
            f"got {len(image_paths)}."
        )

    x = prepare_prediction_stack(
        image_paths,
        full_image_size=config.data.full_image_size,
        crop_height=config.data.crop_height,
        patch_size=config.data.patch_size,
        patch_stride=config.data.patch_stride,
        normalize=config.data.normalize,
        legacy_singleton_axis=config.model.legacy_singleton_axis,
    )
    model = load_trained_model(model_path, compile=False)
    patch_predictions = model.predict(x, verbose=0).reshape(-1)

    return {
        "model_path": str(model_path),
        "num_patch_stacks": int(patch_predictions.shape[0]),
        "mean_quality_score": float(np.mean(patch_predictions)),
        "std_quality_score": float(np.std(patch_predictions)),
        "min_quality_score": float(np.min(patch_predictions)),
        "max_quality_score": float(np.max(patch_predictions)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict SEM material quality from six scale images."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    result = predict_from_images(
        model_path=args.model, image_paths=args.images, config_path=args.config
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
