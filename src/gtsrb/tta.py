"""Deterministic test-time augmentation (TTA).

A fixed set of label-preserving views (small translations, brightness
scaling and a centre zoom; never flips, because signs are directional) is
averaged in probability space. The transforms are deterministic: the same
image always yields the same views, so TTA results are reproducible.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


def tta_views(images: np.ndarray) -> list[np.ndarray]:
    """Return the deterministic TTA views of a batch of images.

    ``images`` is an ``(n, h, w, 3)`` array in 0-255 pixel range. Views:
    identity, translations of +/-2 px horizontally and vertically,
    brightness x0.9 and x1.1, and a centre zoom (crop 87.5% and resize
    back). All views keep the input shape and 0-255 range.
    """
    x = tf.convert_to_tensor(images, dtype=tf.float32)
    views = [x]
    for dy, dx in ((0, 2), (0, -2), (2, 0), (-2, 0)):
        views.append(tf.roll(x, shift=[dy, dx], axis=[1, 2]))
    views.append(tf.clip_by_value(x * 0.9, 0.0, 255.0))
    views.append(tf.clip_by_value(x * 1.1, 0.0, 255.0))
    height, width = int(x.shape[1]), int(x.shape[2])
    crop_h, crop_w = int(height * 0.875), int(width * 0.875)
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    cropped = x[:, top : top + crop_h, left : left + crop_w, :]
    views.append(tf.image.resize(cropped, (height, width)))
    return [view.numpy() for view in views]


def predict_with_tta(
    model: keras.Model, images: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    """Average predicted probabilities over the deterministic TTA views."""
    probabilities = [
        model.predict(view, batch_size=batch_size, verbose=0)
        for view in tta_views(images)
    ]
    return np.mean(probabilities, axis=0)
