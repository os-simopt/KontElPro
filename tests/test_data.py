from pathlib import Path

import numpy as np

from sem_quality.data import parse_sem_filename, split_into_patches


def test_parse_sem_filename():
    meta = parse_sem_filename(Path("sem_001_synthetic_0950x_5kV.tiff"))
    assert meta.batch_id == "001"
    assert meta.scale == "0950x"
    assert meta.voltage == "5kV"


def test_split_into_patches_matches_notebook_geometry():
    image = np.zeros((1024, 2176, 1), dtype=np.uint8)
    patches = split_into_patches(image, patch_size=512, stride=128)
    assert len(patches) == 52
    assert patches[0].shape == (512, 512, 1)
