"""Data loading, patch extraction, and augmentation utilities."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import imageio.v2 as imageio
import numpy as np

try:
    from tensorflow.keras.utils import Sequence as KerasSequence
except ModuleNotFoundError:  # pragma: no cover - only useful for lightweight data-only imports

    class KerasSequence:  # type: ignore[no-redef]
        """Fallback base class when TensorFlow is not installed."""

        pass


@dataclass(frozen=True)
class SemImageMetadata:
    """Metadata parsed from a SEM TIFF filename."""

    path: Path
    batch_id: str
    scale: str
    voltage: str


_NUMERIC_TOKEN = re.compile(r"^\d+$")
_SCALE_TOKEN = re.compile(r"^\d+x$", re.IGNORECASE)
_VOLTAGE_TOKEN = re.compile(r"^\d+(?:\.\d+)?kv$", re.IGNORECASE)


def parse_sem_filename(path: str | Path) -> SemImageMetadata:
    """Parse batch ID, magnification, and voltage from a SEM TIFF filename.

    The original notebook used positional string splitting. For publication, this
    parser is more robust but keeps the same assumptions: filenames must contain
    a numeric batch ID, a scale token such as `0950x`, and a voltage token such as
    `5kV`.
    """

    path = Path(path)
    tokens = path.stem.split("_")

    batch_id = next((token for token in tokens if _NUMERIC_TOKEN.match(token)), None)
    scale = next((token for token in tokens if _SCALE_TOKEN.match(token)), None)
    voltage = next((token for token in tokens if _VOLTAGE_TOKEN.match(token)), None)

    if batch_id is None or scale is None or voltage is None:
        raise ValueError(
            f"Could not parse SEM metadata from filename '{path.name}'. "
            "Expected tokens like '001', '0950x', and '5kV'."
        )

    return SemImageMetadata(path=path, batch_id=batch_id, scale=scale, voltage=voltage)


def load_label_csv(path: str | Path) -> dict[str, float]:
    """Load expert quality labels from a CSV file.

    Expected columns are `batch_id` and `quality_score`.
    """

    labels: dict[str, float] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            labels[str(row["batch_id"]).zfill(3)] = float(row["quality_score"])
    return labels


def read_grayscale_image(path: str | Path) -> np.ndarray:
    """Read a TIFF image and return a two-dimensional grayscale array."""

    image = imageio.imread(path)
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        # Convert RGB/RGBA images defensively. The publication data are expected
        # to be grayscale, but this makes example data and external inputs safer.
        return cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported image shape {image.shape} for '{path}'.")


def preprocess_image(
    image: np.ndarray,
    *,
    full_image_size: tuple[int, int] = (2176, 2048),
    crop_height: int = 1024,
) -> np.ndarray:
    """Resize and crop one SEM image as done in the original notebook.

    Parameters
    ----------
    full_image_size:
        `(width, height)` tuple passed to `cv2.resize`. This follows OpenCV's
        convention and matches the original notebook.
    crop_height:
        Number of top rows kept after resizing. The notebook used this to remove
        the lower label/annotation area from the SEM image.
    """

    resized = cv2.resize(src=image, dsize=full_image_size)
    if resized.ndim != 2:
        raise ValueError(f"Expected a grayscale image after resizing, got shape {resized.shape}.")
    return resized[:crop_height, :]


def split_into_patches(image: np.ndarray, *, patch_size: int, stride: int) -> list[np.ndarray]:
    """Split an image into overlapping square patches.

    This intentionally mirrors the original notebook behavior: patches whose end
    coordinate is exactly equal to the image boundary are skipped because the
    original condition was `start + patch_size >= image_size`.
    """

    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3:
        raise ValueError(f"Expected image shape `(H, W, C)`, got {image.shape}.")

    height, width, _ = image.shape
    patches: list[np.ndarray] = []
    n_rows = height // stride
    n_cols = width // stride

    for row in range(n_rows):
        for col in range(n_cols):
            y0 = row * stride
            x0 = col * stride
            if x0 + patch_size >= width or y0 + patch_size >= height:
                continue
            patches.append(image[y0 : y0 + patch_size, x0 : x0 + patch_size])

    return patches


def _split_train_val_patches(
    patches: Sequence[np.ndarray],
    *,
    image_index: int,
    validation_modulo: int,
    validation_remainder: int,
    validation_fraction: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply the original patch-level train/validation split rule."""

    if image_index % validation_modulo != validation_remainder:
        return list(patches), []

    split_index = int(len(patches) * (1.0 - validation_fraction))
    return list(patches[:split_index]), list(patches[split_index:])


def load_multiscale_dataset(
    *,
    image_dir: str | Path,
    labels: dict[str, float],
    scales: Sequence[str],
    voltage: str = "5kV",
    full_image_size: tuple[int, int] = (2176, 2048),
    crop_height: int = 1024,
    patch_size: int = 512,
    patch_stride: int = 128,
    normalize: bool = True,
    validation_modulo: int = 3,
    validation_remainder: int = 2,
    validation_fraction_within_selected_image: float = 0.5,
    legacy_singleton_axis: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load SEM TIFFs and return aligned multi-scale train/validation arrays.

    Returns
    -------
    x_train, y_train, x_val, y_val:
        `x_*` has shape `(N, S, 1, H, W, C)` when `legacy_singleton_axis=True`,
        otherwise `(N, S, H, W, C)`. `y_*` has shape `(N, 1)`.
    """

    image_dir = Path(image_dir)
    metadata = [parse_sem_filename(path) for path in sorted(image_dir.glob("*.tif*"))]
    selected = [m for m in metadata if m.voltage.lower() == voltage.lower()]

    if not selected:
        raise FileNotFoundError(
            f"No SEM TIFF images matching voltage '{voltage}' found in {image_dir}."
        )

    scale_train_images: list[np.ndarray] = []
    scale_train_labels: list[np.ndarray] = []
    scale_val_images: list[np.ndarray] = []
    scale_val_labels: list[np.ndarray] = []

    for scale in scales:
        scale_items = [m for m in selected if m.scale.lower() == scale.lower()]
        scale_items.sort(key=lambda item: (item.batch_id, item.path.name))
        if not scale_items:
            raise FileNotFoundError(f"No SEM TIFF images found for scale '{scale}'.")

        train_patches: list[np.ndarray] = []
        train_labels: list[float] = []
        val_patches: list[np.ndarray] = []
        val_labels: list[float] = []

        image_index = 0
        for item in scale_items:
            label = labels.get(item.batch_id)
            if label is None or math.isnan(label):
                continue

            image = read_grayscale_image(item.path)
            image = preprocess_image(
                image, full_image_size=full_image_size, crop_height=crop_height
            )
            patches = split_into_patches(image, patch_size=patch_size, stride=patch_stride)
            patch_train, patch_val = _split_train_val_patches(
                patches,
                image_index=image_index,
                validation_modulo=validation_modulo,
                validation_remainder=validation_remainder,
                validation_fraction=validation_fraction_within_selected_image,
            )

            train_patches.extend(patch_train)
            train_labels.extend([label] * len(patch_train))
            val_patches.extend(patch_val)
            val_labels.extend([label] * len(patch_val))
            image_index += 1

        scale_train_images.append(np.asarray(train_patches, dtype=np.float32))
        scale_train_labels.append(np.asarray(train_labels, dtype=np.float32)[:, None])
        scale_val_images.append(np.asarray(val_patches, dtype=np.float32))
        scale_val_labels.append(np.asarray(val_labels, dtype=np.float32)[:, None])

    # Ensure all scales provide the same number of patch samples. This is required
    # because a multi-scale sample consists of one aligned patch per magnification.
    train_lengths = {arr.shape[0] for arr in scale_train_images}
    val_lengths = {arr.shape[0] for arr in scale_val_images}
    if len(train_lengths) != 1 or len(val_lengths) != 1:
        raise ValueError(
            f"Scale sample counts differ. Train counts: {train_lengths}; val counts: {val_lengths}."
        )

    x_train = np.stack(scale_train_images, axis=1)
    x_val = np.stack(scale_val_images, axis=1)
    y_train = np.mean(np.stack(scale_train_labels, axis=1), axis=1)
    y_val = np.mean(np.stack(scale_val_labels, axis=1), axis=1)

    if normalize:
        x_train = x_train / 255.0
        x_val = x_val / 255.0

    if legacy_singleton_axis:
        x_train = np.expand_dims(x_train, axis=2)
        x_val = np.expand_dims(x_val, axis=2)

    return (
        x_train.astype(np.float32),
        y_train.astype(np.float32),
        x_val.astype(np.float32),
        y_val.astype(np.float32),
    )


def random_shift_reflect(image: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
    """Shift an image using reflective padding instead of wrap-around."""

    if shift_y == 0 and shift_x == 0:
        return image

    height, width = image.shape[:2]
    pad_y = abs(shift_y)
    pad_x = abs(shift_x)
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    start_y = pad_y - shift_y
    start_x = pad_x - shift_x
    return padded[start_y : start_y + height, start_x : start_x + width]


class MultiScaleSequence(KerasSequence):
    """Small Keras-compatible sequence for multi-scale SEM augmentation.

    The same random flip/shift is applied to all scales of a sample to preserve
    scale alignment. This is more consistent than creating independent image
    generators for each scale.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        batch_size: int = 1,
        augment: bool = True,
        max_shift: int = 3,
        seed: int = 42,
    ) -> None:
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.augment = augment
        self.max_shift = max_shift
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(x))

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def on_epoch_end(self) -> None:
        self.rng.shuffle(self.indices)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        batch_indices = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        batch_x = self.x[batch_indices].copy()
        batch_y = self.y[batch_indices].copy()

        if self.augment:
            batch_x = self._augment_batch(batch_x)

        return batch_x, batch_y

    def _augment_batch(self, batch_x: np.ndarray) -> np.ndarray:
        # Legacy input shape: (B, S, 1, H, W, C)
        legacy = batch_x.ndim == 6
        for sample_idx in range(batch_x.shape[0]):
            flip_y = self.rng.random() < 0.5
            flip_x = self.rng.random() < 0.5
            shift_y = int(self.rng.integers(-self.max_shift, self.max_shift + 1))
            shift_x = int(self.rng.integers(-self.max_shift, self.max_shift + 1))

            for scale_idx in range(batch_x.shape[1]):
                image = (
                    batch_x[sample_idx, scale_idx, 0] if legacy else batch_x[sample_idx, scale_idx]
                )
                if flip_y:
                    image = np.flip(image, axis=0)
                if flip_x:
                    image = np.flip(image, axis=1)
                image = random_shift_reflect(image, shift_y, shift_x)
                if legacy:
                    batch_x[sample_idx, scale_idx, 0] = image
                else:
                    batch_x[sample_idx, scale_idx] = image
        return batch_x


def prepare_prediction_stack(
    image_paths: Iterable[str | Path],
    *,
    full_image_size: tuple[int, int],
    crop_height: int,
    patch_size: int,
    patch_stride: int,
    normalize: bool = True,
    legacy_singleton_axis: bool = True,
) -> np.ndarray:
    """Prepare one multi-scale SEM sample for prediction.

    Each input image is split into patches. Patches with the same patch index are
    stacked across scales. The returned array can be passed directly to the model.
    """

    scale_patch_lists = []
    for path in image_paths:
        image = read_grayscale_image(path)
        image = preprocess_image(image, full_image_size=full_image_size, crop_height=crop_height)
        patches = split_into_patches(image, patch_size=patch_size, stride=patch_stride)
        scale_patch_lists.append(np.asarray(patches, dtype=np.float32))

    lengths = {arr.shape[0] for arr in scale_patch_lists}
    if len(lengths) != 1:
        raise ValueError(f"Input scales yielded different patch counts: {lengths}.")

    x = np.stack(scale_patch_lists, axis=1)
    if normalize:
        x = x / 255.0
    if legacy_singleton_axis:
        x = np.expand_dims(x, axis=2)
    return x.astype(np.float32)
