"""CNN model with on-the-fly augmentation.

Augmentation layers live inside the model and are active only during
training (``training=True``), so validation, test and prediction always see
clean images. This replaces the original notebook's approach of writing
augmented images into the training folder before splitting, which leaked
augmented copies across partitions. No horizontal flips are used: many
traffic signs are directional, so flipping would change the label's meaning.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from gtsrb.classes import NUM_CLASSES
from gtsrb.data import IMAGE_SIZE, SEED


def build_augmentation(seed: int = SEED) -> keras.Sequential:
    """Training-only augmentation: small geometric and contrast jitter."""
    return keras.Sequential(
        [
            layers.RandomRotation(0.08, seed=seed),
            layers.RandomTranslation(0.10, 0.10, seed=seed),
            layers.RandomZoom(0.10, seed=seed),
            layers.RandomContrast(0.10, seed=seed),
        ],
        name="augmentation",
    )


def _conv_block(
    x: tf.Tensor, filters: int, dropout: float, name: str = ""
) -> tf.Tensor:
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        name=f"{name}_conv1" if name else None,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        name=f"{name}_conv2" if name else None,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu", name=f"{name}_relu" if name else None)(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_model(seed: int = SEED, image_size: int = IMAGE_SIZE) -> keras.Model:
    """Build the classifier. Input: raw uint8-range pixels (0-255), NxNx3.

    Normalisation (rescaling to [0, 1]) is part of the model, so training,
    evaluation and single-image prediction all share identical preprocessing.
    """
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = build_augmentation(seed)(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    x = _conv_block(x, 32, dropout=0.10, name="block1")
    x = _conv_block(x, 64, dropout=0.15, name="block2")
    x = _conv_block(x, 128, dropout=0.20, name="block3")
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="class")(x)
    model = keras.Model(inputs, outputs, name="gtsrb_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model
