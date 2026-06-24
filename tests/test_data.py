from pathlib import Path

import numpy as np
import pytest

from sem_quality.data import (
    MultiScaleSequence,
    load_label_csv,
    load_multiscale_dataset,
    parse_sem_filename,
    split_into_patches,
)


def test_parse_sem_filename():
    meta = parse_sem_filename(Path("CT_006_002_01_02_0005_0950x_5kV.tiff"))
    assert meta.batch_id == "006"
    assert meta.scale == "0950x"
    assert meta.voltage == "5kV"


def test_split_into_patches_matches_notebook_geometry():
    image = np.zeros((1024, 2176, 1), dtype=np.uint8)
    patches = split_into_patches(image, patch_size=512, stride=128)
    assert len(patches) == 52
    assert patches[0].shape == (512, 512, 1)


def test_multiscale_sequence_is_keras_sequence():
    pytest.importorskip("tensorflow")
    from tensorflow.keras.utils import Sequence

    x = np.zeros((2, 6, 1, 8, 8, 1), dtype=np.float32)
    y = np.zeros((2, 1), dtype=np.float32)
    sequence = MultiScaleSequence(x, y, batch_size=1, augment=False)

    assert isinstance(sequence, Sequence)
    batch_x, batch_y = sequence[0]
    assert batch_x.shape == (1, 6, 1, 8, 8, 1)
    assert batch_y.shape == (1, 1)


def test_real_example_dataset_loads():
    labels = load_label_csv("data/example/labels.csv")
    x_train, y_train, x_val, y_val = load_multiscale_dataset(
        image_dir="data/example/sem_tiff",
        labels=labels,
        scales=("0200x", "0270x", "0540x", "0950x", "2650x", "5400x"),
        full_image_size=(256, 256),
        crop_height=256,
        patch_size=64,
        patch_stride=16,
        validation_modulo=3,
        validation_remainder=2,
        validation_fraction_within_selected_image=0.5,
    )

    assert x_train.shape == (360, 6, 1, 64, 64, 1)
    assert y_train.shape == (360, 1)
    assert x_val.shape == (72, 6, 1, 64, 64, 1)
    assert y_val.shape == (72, 1)
    np.testing.assert_allclose(np.unique(y_train), [0.1, 0.5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.unique(y_val), [0.1], rtol=1e-6, atol=1e-6)
