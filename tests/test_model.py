"""Model, augmentation and prediction-preprocessing tests (synthetic data)."""

import numpy as np
import pytest
from PIL import Image

from gtsrb.classes import CLASS_NAMES, NUM_CLASSES, class_name
from gtsrb.model import build_augmentation, build_model
from gtsrb.predict import load_image_for_prediction


@pytest.fixture(scope="module")
def model():
    return build_model(seed=42)


def test_class_names_cover_43_classes():
    assert NUM_CLASSES == 43
    assert class_name(0) == "Speed limit (20 km/h)"
    assert class_name(14) == "Stop"
    assert class_name(42) == CLASS_NAMES[42]
    with pytest.raises(ValueError):
        class_name(43)


def test_model_output_shape_and_probabilities(model):
    batch = np.random.default_rng(0).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    probabilities = model.predict(batch, verbose=0)
    assert probabilities.shape == (4, NUM_CLASSES)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_augmentation_inactive_at_inference():
    """Augmentation must be identity outside training: no leakage into eval."""
    augmentation = build_augmentation(seed=42)
    batch = np.random.default_rng(0).random((4, 32, 32, 3), dtype=np.float32)
    output = augmentation(batch, training=False).numpy()
    assert np.array_equal(output, batch)


def test_augmentation_changes_training_images():
    augmentation = build_augmentation(seed=42)
    batch = np.zeros((8, 32, 32, 3), dtype=np.float32)
    batch[:, 8:24, 8:24] = 1.0
    output = augmentation(batch, training=True).numpy()
    assert not np.array_equal(output, batch)


def test_predict_preprocessing(tmp_path):
    path = tmp_path / "sign.png"
    Image.new("RGB", (64, 48), color=(200, 30, 30)).save(path)
    array = load_image_for_prediction(path)
    assert array.shape == (1, 32, 32, 3)
    assert array.dtype == np.float32
    assert array.max() <= 255.0  # model rescales internally
