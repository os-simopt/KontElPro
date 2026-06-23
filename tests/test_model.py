import pytest


def test_model_builds_with_publication_defaults():
    pytest.importorskip("tensorflow")
    from sem_quality.model import build_sem_quality_model

    model = build_sem_quality_model()
    assert model.input_shape == (None, 6, 1, 512, 512, 1)
    assert model.output_shape == (None, 1)


def test_model_builds_with_small_example_shape():
    pytest.importorskip("tensorflow")
    from sem_quality.model import build_sem_quality_model

    model = build_sem_quality_model(
        patch_size=64,
        encoder_filters=8,
        encoder_blocks=3,
        fusion_filters=(24, 12, 6),
        dense_units=(64, 16),
    )
    assert model.input_shape == (None, 6, 1, 64, 64, 1)
    assert model.output_shape == (None, 1)
