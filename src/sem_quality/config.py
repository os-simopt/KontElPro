"""Configuration utilities for SEM quality regression experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations used by an experiment."""

    image_dir: Path
    label_csv: Path | None = None
    output_dir: Path = Path("outputs/default")
    model_path: Path | None = None


@dataclass(frozen=True)
class DataConfig:
    """Data loading and patch extraction parameters."""

    scales: tuple[str, ...] = ("0200x", "0270x", "0540x", "0950x", "2650x", "5400x")
    voltage: str = "5kV"
    full_image_size: tuple[int, int] = (2176, 2048)  # width, height for cv2.resize
    crop_height: int = 1024
    patch_size: int = 512
    patch_stride: int = 128
    normalize: bool = True
    validation_modulo: int = 3
    validation_remainder: int = 2
    validation_fraction_within_selected_image: float = 0.5


@dataclass(frozen=True)
class ModelConfig:
    """Neural network architecture parameters."""

    legacy_singleton_axis: bool = True
    patch_size: int = 512
    channels: int = 1
    encoder_filters: int = 64
    encoder_blocks: int = 6
    kernel_size: int = 3
    pool_size: int = 2
    dropout_rate: float = 0.1
    leaky_relu_alpha: float = 0.1
    fusion_filters: tuple[int, ...] = (192, 96, 48)
    dense_units: tuple[int, ...] = (1536, 192, 48)
    output_activation: str = "sigmoid"


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop parameters."""

    batch_size: int = 1
    epochs: int = 10000
    learning_rates: tuple[float, ...] = (1.0e-4, 1.0e-5)
    patience: int = 100
    augment: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete experiment configuration."""

    experiment_name: str = "sem_quality_default"
    seed: int = 42
    paths: PathConfig = field(default_factory=lambda: PathConfig(image_dir=Path("data/raw")))
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return tuple()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment configuration from a YAML file."""

    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    path_cfg = raw.get("paths", {})
    data_cfg = raw.get("data", {})
    model_cfg = raw.get("model", {})
    training_cfg = raw.get("training", {})

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "sem_quality_default"),
        seed=int(raw.get("seed", 42)),
        paths=PathConfig(
            image_dir=Path(path_cfg.get("image_dir", "data/raw")),
            label_csv=Path(path_cfg["label_csv"]) if path_cfg.get("label_csv") else None,
            output_dir=Path(path_cfg.get("output_dir", "outputs/default")),
            model_path=Path(path_cfg["model_path"]) if path_cfg.get("model_path") else None,
        ),
        data=DataConfig(
            scales=tuple(data_cfg.get("scales", DataConfig.scales)),
            voltage=data_cfg.get("voltage", "5kV"),
            full_image_size=tuple(data_cfg.get("full_image_size", (2176, 2048))),
            crop_height=int(data_cfg.get("crop_height", 1024)),
            patch_size=int(data_cfg.get("patch_size", 512)),
            patch_stride=int(data_cfg.get("patch_stride", 128)),
            normalize=bool(data_cfg.get("normalize", True)),
            validation_modulo=int(data_cfg.get("validation_modulo", 3)),
            validation_remainder=int(data_cfg.get("validation_remainder", 2)),
            validation_fraction_within_selected_image=float(
                data_cfg.get("validation_fraction_within_selected_image", 0.5)
            ),
        ),
        model=ModelConfig(
            legacy_singleton_axis=bool(model_cfg.get("legacy_singleton_axis", True)),
            patch_size=int(model_cfg.get("patch_size", data_cfg.get("patch_size", 512))),
            channels=int(model_cfg.get("channels", 1)),
            encoder_filters=int(model_cfg.get("encoder_filters", 64)),
            encoder_blocks=int(model_cfg.get("encoder_blocks", 6)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            pool_size=int(model_cfg.get("pool_size", 2)),
            dropout_rate=float(model_cfg.get("dropout_rate", 0.1)),
            leaky_relu_alpha=float(model_cfg.get("leaky_relu_alpha", 0.1)),
            fusion_filters=tuple(model_cfg.get("fusion_filters", (192, 96, 48))),
            dense_units=tuple(model_cfg.get("dense_units", (1536, 192, 48))),
            output_activation=model_cfg.get("output_activation", "sigmoid"),
        ),
        training=TrainingConfig(
            batch_size=int(training_cfg.get("batch_size", 1)),
            epochs=int(training_cfg.get("epochs", 10000)),
            learning_rates=tuple(
                float(v) for v in _as_tuple(training_cfg.get("learning_rates", (1.0e-4, 1.0e-5)))
            ),
            patience=int(training_cfg.get("patience", 100)),
            augment=bool(training_cfg.get("augment", True)),
        ),
    )
