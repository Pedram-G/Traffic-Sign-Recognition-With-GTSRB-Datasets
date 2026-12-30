"""Train the GTSRB CNN and evaluate once on the official test set.

Protocol (fixed seed 42):
1. Official training set (39,209 images) split stratified 90/10 into
   train/validation *before* any augmentation.
2. Augmentation on the fly, training partition only (inside the model).
3. Inverse-frequency class weights for the ~10:1 class imbalance.
4. Early stopping on validation loss; best weights restored.
5. Single final evaluation on the official test set (12,630 images).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from gtsrb.data import (
    EXPECTED_TEST_IMAGES,
    EXPECTED_TRAIN_IMAGES,
    SEED,
    class_weights,
    download_dataset,
    load_official_test,
    load_official_train,
    stratified_split,
)
from gtsrb.evaluate import classification_report, confusion_matrix
from gtsrb.model import build_model
from gtsrb.plotting import (
    plot_confusion_matrix,
    plot_example_predictions,
    plot_training_history,
)


def train(
    data_dir: Path = Path("data"),
    results_dir: Path = Path("results"),
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = SEED,
) -> dict:
    keras.utils.set_random_seed(seed)
    results_dir.mkdir(parents=True, exist_ok=True)

    root = download_dataset(data_dir)
    x_all, y_all = load_official_train(root)
    x_test, y_test = load_official_test(root)
    assert len(x_all) == EXPECTED_TRAIN_IMAGES, len(x_all)
    assert len(x_test) == EXPECTED_TEST_IMAGES, len(x_test)

    # Split BEFORE augmentation; augmentation lives inside the model and
    # only ever sees the training partition.
    x_train, y_train, x_val, y_val = stratified_split(x_all, y_all, seed=seed)
    print(f"train={len(x_train)} validation={len(x_val)} test={len(x_test)}")

    model = build_model(seed=seed)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
        ),
    ]
    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights(y_train),
        callbacks=callbacks,
        verbose=2,
    )
    training_seconds = time.time() - start
    epochs_run = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    val_loss, val_accuracy = model.evaluate(x_val, y_val, verbose=0)
    # The official test set is touched exactly once, here.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(x_test, batch_size=256, verbose=0), axis=1)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    model_path = results_dir / "best_model.keras"
    model.save(model_path)

    plot_training_history(history.history, results_dir / "training_history.png")
    plot_training_history(history.history, results_dir / "training_history.svg")
    plot_confusion_matrix(cm, results_dir / "confusion_matrix.png")
    plot_confusion_matrix(cm, results_dir / "confusion_matrix.svg")
    rng = np.random.default_rng(seed)
    example_idx = rng.choice(len(x_test), size=12, replace=False)
    plot_example_predictions(
        x_test[example_idx],
        y_test[example_idx],
        y_pred[example_idx],
        results_dir / "example_predictions.png",
    )

    with (results_dir / "classification_report.json").open("w") as fh:
        json.dump(report, fh, indent=2)
    with (results_dir / "per_class_metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "class_id",
                "class_name",
                "precision",
                "recall",
                "f1",
                "support",
            ],
        )
        writer.writeheader()
        writer.writerows(report["per_class"])

    results = {
        "seed": seed,
        "dataset": {
            "official_train_images": int(len(x_all)),
            "train_partition": int(len(x_train)),
            "validation_partition": int(len(x_val)),
            "official_test_images": int(len(x_test)),
            "classes": 43,
        },
        "training": {
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "training_seconds": round(training_seconds, 1),
            "parameters": int(model.count_params()),
        },
        "validation": {
            "loss": round(float(val_loss), 4),
            "accuracy": round(float(val_accuracy), 4),
        },
        "test": {
            "loss": round(float(test_loss), 4),
            "accuracy": round(float(test_accuracy), 4),
            "macro_f1": report["macro_avg"]["f1"],
            "weighted_f1": report["weighted_avg"]["f1"],
        },
        "environment": {
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
        },
    }
    with (results_dir / "results.json").open("w") as fh:
        json.dump(results, fh, indent=2)
    with (results_dir / "results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "loss", "accuracy"])
        writer.writerow(
            [
                "validation",
                results["validation"]["loss"],
                results["validation"]["accuracy"],
            ]
        )
        writer.writerow(["test", results["test"]["loss"], results["test"]["accuracy"]])

    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.data_dir, args.results_dir, args.epochs, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
