"""Split-integrity tests: the anti-leakage guarantees of the protocol."""

import numpy as np
import pytest

from gtsrb.classes import NUM_CLASSES
from gtsrb.data import class_weights, stratified_split


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    # Unique pixel value per image so partition membership is traceable.
    n_per_class = 100
    x = np.zeros((NUM_CLASSES * n_per_class, 32, 32, 3), dtype=np.uint8)
    y = np.repeat(np.arange(NUM_CLASSES), n_per_class)
    ids = rng.permutation(len(y))
    x[:, 0, 0, 0] = (ids % 256).astype(np.uint8)
    x[:, 0, 0, 1] = (ids // 256).astype(np.uint8)
    return x, y, ids


def _ids_of(x):
    return x[:, 0, 0, 0].astype(int) + 256 * x[:, 0, 0, 1].astype(int)


def test_split_is_disjoint_and_complete(synthetic):
    x, y, ids = synthetic
    x_train, _, x_val, _ = stratified_split(x, y, val_fraction=0.10, seed=42)
    train_ids, val_ids = set(_ids_of(x_train)), set(_ids_of(x_val))
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(ids.tolist())


def test_split_is_stratified(synthetic):
    x, y, _ = synthetic
    _, y_train, _, y_val = stratified_split(x, y, val_fraction=0.10, seed=42)
    assert np.all(np.bincount(y_val, minlength=NUM_CLASSES) == 10)
    assert np.all(np.bincount(y_train, minlength=NUM_CLASSES) == 90)


def test_split_is_reproducible(synthetic):
    x, y, _ = synthetic
    first = stratified_split(x, y, seed=42)
    second = stratified_split(x, y, seed=42)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)


def test_class_weights_inverse_frequency():
    y = np.concatenate([np.zeros(430, dtype=int), np.arange(1, NUM_CLASSES)])
    weights = class_weights(y)
    assert weights[0] < weights[1]
    counts = np.bincount(y, minlength=NUM_CLASSES)
    assert weights[1] == pytest.approx(len(y) / (NUM_CLASSES * counts[1]))
