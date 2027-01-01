"""Predict the traffic-sign class of a single image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from gtsrb.classes import class_name

MAIN_IMAGE_SIZE = 48  # shipped model input (v1.2.0)

DEFAULT_MODEL = Path("results/best_model.keras")


def load_image_for_prediction(path: Path) -> np.ndarray:
    """Load an image as a (1, 48, 48, 3) uint8-range array.

    The model contains its own rescaling layer, so pixels stay in 0-255,
    exactly as during training.
    """
    with Image.open(path) as img:
        resized = img.convert("RGB").resize(
            (MAIN_IMAGE_SIZE, MAIN_IMAGE_SIZE), Image.BILINEAR
        )
        array = np.asarray(resized, dtype=np.float32)
    return array[np.newaxis, ...]


def predict(path: Path, model_path: Path = DEFAULT_MODEL, top_k: int = 3) -> list:
    model = keras.models.load_model(model_path)
    probabilities = model.predict(load_image_for_prediction(path), verbose=0)[0]
    order = np.argsort(probabilities)[::-1][:top_k]
    return [
        (int(class_id), class_name(int(class_id)), float(probabilities[class_id]))
        for class_id in order
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a traffic-sign image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    for rank, (class_id, name, probability) in enumerate(
        predict(args.image, args.model, args.top_k), start=1
    ):
        print(f"{rank}. class {class_id}: {name} ({probability:.2%})")


if __name__ == "__main__":
    main()
