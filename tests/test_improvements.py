"""Tests for track-aware split, TTA, Grad-CAM and ONNX export (synthetic)."""

import numpy as np
import pytest

from gtsrb.classes import NUM_CLASSES
from gtsrb.data import (
    track_aware_split,
    track_aware_split_indices,
    track_id_from_filename,
)
from gtsrb.tta import predict_with_tta, tta_views


@pytest.fixture
def tracked():
    """10 tracks of 30 frames per class, unique group per track."""
    rng = np.random.default_rng(0)
    y, groups = [], []
    for class_id in range(NUM_CLASSES):
        for track in range(10):
            y.extend([class_id] * 30)
            groups.extend([class_id * 100_000 + track] * 30)
    y = np.asarray(y)
    groups = np.asarray(groups)
    order = rng.permutation(len(y))
    return y[order], groups[order]


def test_track_id_parsing():
    assert track_id_from_filename("00007_00012.ppm", 27) == 27 * 100_000 + 7
    assert track_id_from_filename("00000_00000.ppm", 0) == 0


def test_track_split_has_no_group_overlap(tracked):
    y, groups = tracked
    train_idx, val_idx = track_aware_split_indices(y, groups, seed=42)
    assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
    assert len(train_idx) + len(val_idx) == len(y)
    # Approximately stratified: exactly one 30-frame track per class (10%).
    assert np.all(np.bincount(y[val_idx], minlength=NUM_CLASSES) == 30)


def test_track_split_reproducible_and_seed_sensitive(tracked):
    y, groups = tracked
    first = track_aware_split_indices(y, groups, seed=42)
    second = track_aware_split_indices(y, groups, seed=42)
    other = track_aware_split_indices(y, groups, seed=1)
    assert np.array_equal(first[1], second[1])
    assert not np.array_equal(np.sort(first[1]), np.sort(other[1]))


def test_track_aware_split_shapes(tracked):
    y, groups = tracked
    x = np.zeros((len(y), 4, 4, 3), dtype=np.uint8)
    x_train, y_train, x_val, y_val = track_aware_split(x, y, groups, seed=42)
    assert len(x_train) == len(y_train)
    assert len(x_val) == len(y_val)
    assert len(x_train) + len(x_val) == len(y)


def test_tta_views_deterministic_and_shaped():
    images = np.random.default_rng(0).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    first = tta_views(images)
    second = tta_views(images)
    assert len(first) == 8
    for a, b in zip(first, second, strict=True):
        assert a.shape == images.shape
        assert np.array_equal(a, b)
    assert np.array_equal(first[0], images.astype(np.float32))


def test_predict_with_tta_averages_probabilities():
    from gtsrb.model import build_model

    model = build_model(seed=42)
    images = np.random.default_rng(0).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    probabilities = predict_with_tta(model, images)
    assert probabilities.shape == (2, NUM_CLASSES)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_gradcam_heatmap_shape_and_range():
    from gtsrb.gradcam import gradcam_heatmap
    from gtsrb.model import build_model

    model = build_model(seed=42)
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    heatmap, class_id = gradcam_heatmap(model, image)
    assert heatmap.shape == (32, 32)
    assert 0.0 <= heatmap.min() <= heatmap.max() <= 1.0
    assert 0 <= class_id < NUM_CLASSES


def test_onnx_export_parity(tmp_path):
    """ONNX parity on a synthetic batch; skipped without the onnx extra.

    CI installs only the dev extra, so tf2onnx/onnxruntime may be absent
    there; the real parity check on the trained model is recorded in
    results/results.json when the model is trained with the extra present.
    """
    pytest.importorskip("tf2onnx")
    pytest.importorskip("onnxruntime")
    from gtsrb.model import build_model
    from gtsrb.onnx_export import export_to_onnx, onnx_predict_probabilities

    model = build_model(seed=42)
    keras_path = tmp_path / "model.keras"
    onnx_path = tmp_path / "model.onnx"
    model.save(keras_path)
    export_to_onnx(keras_path, onnx_path)
    images = np.random.default_rng(0).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    keras_probabilities = model.predict(images, verbose=0)
    onnx_probabilities = onnx_predict_probabilities(onnx_path, images)
    assert onnx_probabilities.shape == keras_probabilities.shape
    assert np.max(np.abs(keras_probabilities - onnx_probabilities)) < 1e-4


def test_centre_crop_square():
    from PIL import Image

    from gtsrb.transfer import centre_crop_square

    image = Image.new("RGB", (200, 100), (255, 0, 0))
    cropped = centre_crop_square(image)
    assert cropped.size == (100, 100)
