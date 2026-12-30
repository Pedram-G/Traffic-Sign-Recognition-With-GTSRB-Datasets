"""Minimal Gradio demo: upload a traffic-sign image, get the top predictions.

Uses the ONNX model (no TensorFlow needed at inference time)::

    pip install -e ".[onnx,demo]"
    python app.py

The demo is local-only; nothing is deployed anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gtsrb.classes import class_name
from gtsrb.onnx_export import DEFAULT_ONNX_MODEL, onnx_predict_probabilities

IMAGE_SIZE = 32


def classify(image: Image.Image | None) -> dict[str, float]:
    """Return top-5 class probabilities for an uploaded image."""
    if image is None:
        return {}
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]
    probabilities = onnx_predict_probabilities(Path(DEFAULT_ONNX_MODEL), array)[0]
    order = np.argsort(probabilities)[::-1][:5]
    return {
        f"{int(class_id)}: {class_name(int(class_id))}": float(probabilities[class_id])
        for class_id in order
    }


def main() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Traffic sign image"),
        outputs=gr.Label(num_top_classes=5, label="Predictions"),
        title="GTSRB Traffic Sign Recognition",
        description=(
            "CNN trained on the German Traffic Sign Recognition Benchmark "
            "(43 classes). Upload a cropped traffic-sign image."
        ),
    )
    demo.launch()


if __name__ == "__main__":
    main()
