"""Export the trained Keras model to ONNX and run ONNX inference.

ONNX makes the model usable outside TensorFlow (e.g. the Gradio demo in
``app.py`` or an edge runtime). Requires the optional ``onnx`` extra::

    pip install -e ".[onnx]"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tensorflow import keras

from gtsrb.classes import class_name
from gtsrb.predict import load_image_for_prediction

DEFAULT_KERAS_MODEL = Path("results/best_model.keras")
DEFAULT_ONNX_MODEL = Path("results/best_model.onnx")


def export_to_onnx(
    keras_path: Path = DEFAULT_KERAS_MODEL,
    onnx_path: Path = DEFAULT_ONNX_MODEL,
) -> Path:
    """Convert a saved Keras model to ONNX (opset 13) via tf2onnx."""
    import tf2onnx

    model = keras.models.load_model(keras_path)
    spec = (tf_input_spec(model),)
    tf2onnx.convert.from_keras(
        model, input_signature=spec, opset=13, output_path=str(onnx_path)
    )
    return onnx_path


def tf_input_spec(model: keras.Model):
    import tensorflow as tf

    shape = model.input_shape
    return tf.TensorSpec(
        shape=(None, shape[1], shape[2], shape[3]),
        dtype=tf.float32,
        name="image",
    )


def onnx_predict_probabilities(onnx_path: Path, images: np.ndarray) -> np.ndarray:
    """Run an ONNX model on a batch of 0-255 images; returns probabilities."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: images.astype(np.float32)})
    return np.asarray(outputs[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export results/best_model.keras to results/best_model.onnx",
    )
    parser.add_argument(
        "image", type=Path, nargs="?", help="Image to classify with the ONNX model"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_ONNX_MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.export:
        path = export_to_onnx(onnx_path=args.model)
        print(f"Exported ONNX model to {path}")
        return
    if args.image is None:
        parser.error("give an image path or --export")
    session_input = load_image_for_prediction(args.image)
    probabilities = onnx_predict_probabilities(args.model, session_input)[0]
    order = np.argsort(probabilities)[::-1][: args.top_k]
    for rank, class_id in enumerate(order, start=1):
        print(
            f"{rank}. class {int(class_id)}: {class_name(int(class_id))} "
            f"({probabilities[class_id]:.2%})"
        )


if __name__ == "__main__":
    main()
