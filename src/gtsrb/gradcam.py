"""Grad-CAM explanations for the GTSRB CNN.

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature
maps by the gradient of the predicted-class score, producing a coarse
heatmap of the image regions that drove the prediction. Used here for
error analysis: do correct predictions attend to the sign itself, and
what do failures on the weakest classes attend to?
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

LAST_CONV_LAYER = "block3_relu"


def gradcam_heatmap(
    model: keras.Model,
    image: np.ndarray,
    class_id: int | None = None,
    layer_name: str = LAST_CONV_LAYER,
) -> tuple[np.ndarray, int]:
    """Grad-CAM heatmap for one image, normalised to [0, 1] at input size.

    ``image`` is ``(h, w, 3)`` in 0-255 range. Returns ``(heatmap,
    class_id)`` where ``class_id`` is the explained class (the predicted
    class unless one is given).
    """
    grad_model = keras.Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output],
    )
    batch = tf.convert_to_tensor(image[np.newaxis, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(batch, training=False)
        if class_id is None:
            class_id = int(tf.argmax(predictions[0]).numpy())
        score = predictions[:, class_id]
    gradients = tape.gradient(score, conv_output)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_output[0] * weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    maximum = tf.reduce_max(heatmap)
    if float(maximum) > 0:
        heatmap = heatmap / maximum
    resized = tf.image.resize(
        heatmap[..., tf.newaxis], (image.shape[0], image.shape[1])
    )
    return resized.numpy()[..., 0], class_id


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45):
    """Blend a heatmap over an image; returns a float RGB array in [0, 1]."""
    import matplotlib.cm as cm

    coloured = cm.jet(heatmap)[..., :3]
    base = image.astype(np.float64) / 255.0
    return np.clip((1 - alpha) * base + alpha * coloured, 0.0, 1.0)
