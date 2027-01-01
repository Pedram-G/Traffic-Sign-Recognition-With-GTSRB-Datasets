"""Transfer-learning comparison and real-photo sanity check (v1.2.0).

MobileNetV2 (ImageNet weights, frozen backbone) is compared with the
from-scratch CNN under the same track-aware split (seed 42) and the same
official test set. Only a small classification head is trained, on frozen
features, so the comparison isolates the value of pretraining; it is not a
fine-tuned model and no augmentation is applied to the frozen features.

The real-photo check downloads three street photographs of German signs
(not committed to this repository), centre-crops the sign, and runs the
shipped 48x48 model. It is a qualitative sanity check on three images,
not a benchmark.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

from gtsrb.classes import CLASS_NAMES, NUM_CLASSES
from gtsrb.data import (
    class_weights,
    load_official_test,
    load_official_train_with_groups,
    track_aware_split_indices,
)

MOBILENET_SIZE = 96
MAIN_IMAGE_SIZE = 48

REAL_PHOTOS = [
    {
        "name": "stop",
        "expected_class": 14,
        "url": "https://www.blitzeranwalt.com/wp-content/uploads/2025/01/"
        "panel-1596587_1920.jpg",
        "source_page": "https://www.blitzeranwalt.com/blog/"
        "keine-entlastung-bei-geschwindigkeitsueberschreitung-trotz-"
        "verwirrender-beschilderung/",
    },
    {
        "name": "speed_limit_30",
        "expected_class": 1,
        "url": "https://www.weka.de/wp-content/uploads/2026/04/"
        "Tempo30_Uwe-Schmidt-1312x520.jpg.webp",
        "source_page": "https://www.weka.de/ordnungsamt-gewerbeamt/"
        "schulwege-wer-darf-tempo-30-beantragen/",
    },
    {
        "name": "no_vehicles",
        "expected_class": 15,
        "url": "https://fotos.verwaltungsportal.de/news/6/5/4/0/3/7/"
        "gross/142473218.jpg",
        "source_page": "https://www.rangsdorf.de/news/1/654037/nachrichten/"
        "sperrung-der-kienitzer-stra",
    },
]


def centre_crop_square(image: Image.Image) -> Image.Image:
    """Crop the largest centred square (the sign fills the frame centre)."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def _features(backbone: keras.Model, x: np.ndarray) -> np.ndarray:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    chunks = []
    for start in range(0, len(x), 2000):
        chunk = preprocess_input(x[start : start + 2000].astype(np.float32))
        chunks.append(backbone.predict(chunk, batch_size=128, verbose=0))
    return np.concatenate(chunks)


def run_mobilenet_comparison(root: Path, seed: int = 42) -> dict:
    """Frozen MobileNetV2 + trained head, same split/test as the CNN."""
    keras.utils.set_random_seed(seed)
    x, y, groups = load_official_train_with_groups(root, image_size=MOBILENET_SIZE)
    x_test, y_test = load_official_test(root, image_size=MOBILENET_SIZE)
    train_idx, val_idx = track_aware_split_indices(y, groups, seed=seed)

    backbone = keras.applications.MobileNetV2(
        input_shape=(MOBILENET_SIZE, MOBILENET_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False
    start = time.time()
    f_train = _features(backbone, x[train_idx])
    f_val = _features(backbone, x[val_idx])
    f_test = _features(backbone, x_test)
    feature_seconds = time.time() - start

    head = keras.Sequential(
        [
            keras.Input(shape=(f_train.shape[1],)),
            layers.Dropout(0.30),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    start = time.time()
    history = head.fit(
        f_train,
        y[train_idx],
        validation_data=(f_val, y[val_idx]),
        epochs=30,
        batch_size=64,
        class_weight=class_weights(y[train_idx]),
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3),
        ],
        verbose=0,
    )
    head_seconds = time.time() - start
    val_loss, val_acc = head.evaluate(f_val, y[val_idx], verbose=0)
    test_loss, test_acc = head.evaluate(f_test, y_test, verbose=0)
    predicted = np.argmax(head.predict(f_test, batch_size=256, verbose=0), axis=1)
    macro_f1 = float(
        np.mean(
            [
                _f1(y_test, predicted, c)
                for c in range(NUM_CLASSES)
                if (y_test == c).any()
            ]
        )
    )
    return {
        "model": "MobileNetV2 (ImageNet, frozen backbone) + MLP head",
        "image_size": MOBILENET_SIZE,
        "seed": seed,
        "split": "track-aware 90/10, same indices as CNN seed 42",
        "train_partition": int(len(train_idx)),
        "validation_partition": int(len(val_idx)),
        "backbone_parameters": int(backbone.count_params()),
        "head_parameters": int(head.count_params()),
        "epochs_run": len(history.history["loss"]),
        "feature_extraction_seconds": round(feature_seconds, 1),
        "head_training_seconds": round(head_seconds, 1),
        "validation": {
            "loss": round(float(val_loss), 4),
            "accuracy": round(float(val_acc), 4),
        },
        "test": {
            "loss": round(float(test_loss), 4),
            "accuracy": round(float(test_acc), 4),
            "macro_f1": round(macro_f1, 4),
        },
        "note": "Frozen features, no augmentation, no fine-tuning; "
        "single seed. Compared with the from-scratch CNN in README.",
    }


def _f1(y_true: np.ndarray, y_pred: np.ndarray, class_id: int) -> float:
    tp = int(((y_pred == class_id) & (y_true == class_id)).sum())
    fp = int(((y_pred == class_id) & (y_true != class_id)).sum())
    fn = int(((y_pred != class_id) & (y_true == class_id)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def run_real_photo_check(
    model_path: Path, download_dir: Path, image_size: int = MAIN_IMAGE_SIZE
) -> dict:
    """Predict three downloaded street photos with the shipped model."""
    download_dir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path)
    records = []
    for photo in REAL_PHOTOS:
        suffix = ".webp" if photo["url"].endswith(".webp") else ".jpg"
        path = download_dir / f"{photo['name']}{suffix}"
        if not path.exists():
            request = urllib.request.Request(
                photo["url"], headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        with Image.open(path) as img:
            crop = centre_crop_square(img.convert("RGB")).resize(
                (image_size, image_size), Image.BILINEAR
            )
        array = np.asarray(crop, dtype=np.float32)[np.newaxis, ...]
        probabilities = model.predict(array, verbose=0)[0]
        order = np.argsort(probabilities)[::-1][:3]
        records.append(
            {
                "name": photo["name"],
                "expected_class": photo["expected_class"],
                "expected_name": CLASS_NAMES[photo["expected_class"]],
                "predicted_class": int(order[0]),
                "predicted_name": CLASS_NAMES[int(order[0])],
                "correct": bool(int(order[0]) == photo["expected_class"]),
                "top3": [
                    {
                        "class": int(c),
                        "name": CLASS_NAMES[int(c)],
                        "probability": round(float(probabilities[c]), 4),
                    }
                    for c in order
                ],
                "source_page": photo["source_page"],
                "image_url": photo["url"],
            }
        )
    return {
        "model": str(model_path),
        "image_size": image_size,
        "preprocessing": "largest centred square crop, resized; "
        "photos downloaded at run time, not committed",
        "n_photos": len(records),
        "n_correct": int(sum(r["correct"] for r in records)),
        "photos": records,
        "note": "Qualitative sanity check on three street photographs, "
        "not a benchmark.",
    }


def main() -> None:
    root = Path("data/GTSRB")
    mobilenet = run_mobilenet_comparison(root)
    Path("results/transfer_mobilenet.json").write_text(
        json.dumps(mobilenet, indent=2) + "\n"
    )
    print(json.dumps(mobilenet, indent=2))
    real = run_real_photo_check(
        Path("results/best_model.keras"), Path("data/real_photos")
    )
    Path("results/real_photo_check.json").write_text(json.dumps(real, indent=2) + "\n")
    print(json.dumps(real, indent=2))


if __name__ == "__main__":
    main()
