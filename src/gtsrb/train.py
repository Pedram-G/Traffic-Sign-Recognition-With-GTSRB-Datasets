"""Train the GTSRB CNN (multi-seed, track-aware) and evaluate on the test set.

Protocol:
1. Official training set (39,209 images, 1,307 video tracks) split
   track-aware 90/10 into train/validation *before* any augmentation, so
   near-duplicate frames of one physical sign never straddle the split.
2. Augmentation on the fly, training partition only (inside the model).
3. Inverse-frequency class weights for the ~10:1 class imbalance.
4. Early stopping on validation loss; best weights restored.
5. Repeated for several seeds; validation and official-test metrics are
   reported as mean +/- std. The shipped model is the seed with the best
   *validation* accuracy (never selected on test).
6. Optional deterministic test-time augmentation (TTA) and a 48x48-input
   ablation, reported honestly against the 32x32 baseline.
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

from gtsrb.classes import CLASS_NAMES
from gtsrb.data import (
    EXPECTED_TEST_IMAGES,
    EXPECTED_TRAIN_IMAGES,
    IMAGE_SIZE,
    SEED,
    class_weights,
    download_dataset,
    load_official_test,
    load_official_train_with_groups,
    track_aware_split_indices,
)
from gtsrb.evaluate import classification_report, confusion_matrix
from gtsrb.model import build_model
from gtsrb.plotting import (
    plot_confusion_matrix,
    plot_example_predictions,
    plot_gradcam_examples,
    plot_training_history,
)
from gtsrb.tta import predict_with_tta

DEFAULT_SEEDS = (42, 1, 7)
WEAKEST_CLASSES = (27, 30, 29)  # Pedestrians, ice/snow, Bicycles crossing


def _train_one_seed(
    x_all: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    image_size: int,
) -> dict:
    keras.utils.set_random_seed(seed)
    train_idx, val_idx = track_aware_split_indices(y_all, groups, seed=seed)
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    print(
        f"[seed {seed}] train={len(x_train)} validation={len(x_val)} "
        f"val_tracks={len(np.unique(groups[val_idx]))} "
        f"train_tracks={len(np.unique(groups[train_idx]))}"
    )
    model = build_model(seed=seed, image_size=image_size)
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
    val_loss, val_accuracy = model.evaluate(x_val, y_val, verbose=0)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    test_probabilities = model.predict(x_test, batch_size=256, verbose=0)
    y_pred = np.argmax(test_probabilities, axis=1)
    report = classification_report(y_test, y_pred)
    return {
        "seed": seed,
        "image_size": image_size,
        "model": model,
        "history": history.history,
        "train_partition": int(len(x_train)),
        "validation_partition": int(len(x_val)),
        "validation_tracks": int(len(np.unique(groups[val_idx]))),
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "training_seconds": round(training_seconds, 1),
        "parameters": int(model.count_params()),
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
        "report": report,
        "y_pred": y_pred,
        "test_probabilities": test_probabilities,
    }


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 4),
    }


def _public_run(run: dict) -> dict:
    keys = (
        "seed",
        "image_size",
        "train_partition",
        "validation_partition",
        "validation_tracks",
        "epochs_run",
        "best_epoch",
        "training_seconds",
        "parameters",
        "validation",
        "test",
    )
    return {key: run[key] for key in keys}


def train(
    data_dir: Path = Path("data"),
    results_dir: Path = Path("results"),
    epochs: int = 25,
    batch_size: int = 64,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    image_size: int = IMAGE_SIZE,
    with_tta: bool = True,
    with_48_ablation: bool = True,
    ablation_epochs: int | None = 20,
) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    root = download_dataset(data_dir)
    x_all, y_all, groups = load_official_train_with_groups(root, image_size=image_size)
    x_test, y_test = load_official_test(root, image_size=image_size)
    assert len(x_all) == EXPECTED_TRAIN_IMAGES, len(x_all)
    assert len(x_test) == EXPECTED_TEST_IMAGES, len(x_test)
    print(
        f"official train={len(x_all)} tracks={len(np.unique(groups))} "
        f"test={len(x_test)} image_size={image_size}"
    )

    runs = [
        _train_or_load_seed(
            x_all,
            y_all,
            groups,
            x_test,
            y_test,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            image_size=image_size,
            results_dir=results_dir,
        )
        for seed in seeds
    ]
    # Ship the seed with the best validation accuracy (never chosen on test).
    best = max(runs, key=lambda run: run["validation"]["accuracy"])
    model = best["model"]
    model.save(results_dir / "best_model.keras")

    cm = confusion_matrix(y_test, best["y_pred"])
    plot_training_history(best["history"], results_dir / "training_history.png")
    plot_training_history(best["history"], results_dir / "training_history.svg")
    plot_confusion_matrix(cm, results_dir / "confusion_matrix.png")
    plot_confusion_matrix(cm, results_dir / "confusion_matrix.svg")
    rng = np.random.default_rng(best["seed"])
    example_idx = rng.choice(len(x_test), size=12, replace=False)
    plot_example_predictions(
        x_test[example_idx],
        y_test[example_idx],
        best["y_pred"][example_idx],
        results_dir / "example_predictions.png",
    )
    _write_gradcam_figure(model, x_test, y_test, best["y_pred"], results_dir)

    with (results_dir / "classification_report.json").open("w") as fh:
        json.dump(best["report"], fh, indent=2)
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
        writer.writerows(best["report"]["per_class"])

    multi_seed = {
        "seeds": list(seeds),
        "image_size": image_size,
        "split": "track-aware 90/10 (whole video tracks; no track on both sides)",
        "runs": [_public_run(run) for run in runs],
        "validation_accuracy": _mean_std(
            [run["validation"]["accuracy"] for run in runs]
        ),
        "test_accuracy": _mean_std([run["test"]["accuracy"] for run in runs]),
        "test_macro_f1": _mean_std([run["test"]["macro_f1"] for run in runs]),
        "best_seed_by_validation": best["seed"],
    }

    if with_tta:
        tta_accuracies = []
        for run in runs:
            probabilities = predict_with_tta(run["model"], x_test)
            accuracy = float((np.argmax(probabilities, axis=1) == y_test).mean())
            tta_accuracies.append(round(accuracy, 4))
            print(f"[seed {run['seed']}] TTA test accuracy={accuracy:.4f}")
        multi_seed["tta"] = {
            "views": 8,
            "test_accuracy_per_seed": tta_accuracies,
            "test_accuracy": _mean_std(tta_accuracies),
        }

    if with_48_ablation:
        multi_seed["ablation_48x48"] = _run_48_ablation(
            root,
            groups,
            epochs=ablation_epochs or epochs,
            batch_size=batch_size,
            results_dir=results_dir,
        )

    with (results_dir / "multi_seed_results.json").open("w") as fh:
        json.dump(multi_seed, fh, indent=2)
    with (results_dir / "multi_seed_results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "seed",
                "image_size",
                "validation_accuracy",
                "test_accuracy",
                "test_macro_f1",
                "epochs_run",
                "training_seconds",
            ]
        )
        for run in runs:
            writer.writerow(
                [
                    run["seed"],
                    image_size,
                    run["validation"]["accuracy"],
                    run["test"]["accuracy"],
                    run["test"]["macro_f1"],
                    run["epochs_run"],
                    run["training_seconds"],
                ]
            )

    results = {
        "seed": best["seed"],
        "seeds": list(seeds),
        "dataset": {
            "official_train_images": int(len(x_all)),
            "official_train_tracks": int(len(np.unique(groups))),
            "train_partition": best["train_partition"],
            "validation_partition": best["validation_partition"],
            "validation_tracks": best["validation_tracks"],
            "official_test_images": int(len(x_test)),
            "classes": 43,
            "split": "track-aware 90/10, split before augmentation",
        },
        "training": {
            "epochs_run": best["epochs_run"],
            "best_epoch": best["best_epoch"],
            "batch_size": batch_size,
            "training_seconds": best["training_seconds"],
            "parameters": best["parameters"],
            "image_size": image_size,
        },
        "validation": best["validation"],
        "test": best["test"],
        "multi_seed": {
            "validation_accuracy": multi_seed["validation_accuracy"],
            "test_accuracy": multi_seed["test_accuracy"],
            "test_macro_f1": multi_seed["test_macro_f1"],
        },
        "environment": {
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
        },
    }
    if with_tta:
        results["tta_test_accuracy"] = multi_seed["tta"]["test_accuracy"]
    if with_48_ablation:
        results["ablation_48x48"] = multi_seed["ablation_48x48"]
    with (results_dir / "results.json").open("w") as fh:
        json.dump(results, fh, indent=2)
    with (results_dir / "results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "split", "loss", "accuracy"])
        writer.writerow(
            [
                best["seed"],
                "validation",
                best["validation"]["loss"],
                best["validation"]["accuracy"],
            ]
        )
        writer.writerow(
            [best["seed"], "test", best["test"]["loss"], best["test"]["accuracy"]]
        )

    _export_onnx_and_check_parity(model, x_test[:64], results_dir, results)
    with (results_dir / "results.json").open("w") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))
    return results


def _train_or_load_seed(
    x_all,
    y_all,
    groups,
    x_test,
    y_test,
    *,
    seed,
    epochs,
    batch_size,
    image_size,
    results_dir,
) -> dict:
    """Train one seed, checkpointing to results/checkpoints for resumability.

    Long CPU runs can be interrupted; a completed seed is reloaded from its
    checkpoint (model, metrics, history, predictions) instead of retrained.
    Checkpoints are local working files, not committed.
    """
    checkpoint_dir = results_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem = checkpoint_dir / f"seed{seed}_{image_size}px_{epochs}ep"
    meta_path = stem.with_suffix(".json")
    if meta_path.exists() and stem.with_suffix(".keras").exists():
        print(f"[seed {seed}] loading checkpoint {stem}")
        meta = json.loads(meta_path.read_text())
        run = dict(meta)
        run["model"] = keras.models.load_model(stem.with_suffix(".keras"))
        run["y_pred"] = np.load(stem.with_suffix(".npy"))
        return run
    run = _train_one_seed(
        x_all,
        y_all,
        groups,
        x_test,
        y_test,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        image_size=image_size,
    )
    run["model"].save(stem.with_suffix(".keras"))
    np.save(stem.with_suffix(".npy"), run["y_pred"])
    meta = _public_run(run)
    meta["history"] = {
        k: [float(v) for v in vals] for k, vals in run["history"].items()
    }
    meta["report"] = run["report"]
    meta_path.write_text(json.dumps(meta, indent=2))
    return run


def _run_48_ablation(
    root: Path,
    groups: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    results_dir: Path,
) -> dict:
    """One 48x48-input run (seed 42) as an ablation against 32x32."""
    x_all, y_all, groups48 = load_official_train_with_groups(root, image_size=48)
    x_test, y_test = load_official_test(root, image_size=48)
    assert np.array_equal(groups, groups48)
    run = _train_or_load_seed(
        x_all,
        y_all,
        groups48,
        x_test,
        y_test,
        seed=SEED,
        epochs=epochs,
        batch_size=batch_size,
        image_size=48,
        results_dir=results_dir,
    )
    return _public_run(run)


def _write_gradcam_figure(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    results_dir: Path,
) -> None:
    """Grad-CAM panels: correct examples plus weakest-class failures."""
    from gtsrb.gradcam import gradcam_heatmap, overlay_heatmap

    rng = np.random.default_rng(0)
    correct = np.flatnonzero(y_pred == y_test)
    chosen = list(rng.choice(correct, size=3, replace=False))
    for class_id in WEAKEST_CLASSES:
        failures = np.flatnonzero((y_test == class_id) & (y_pred != y_test))
        if len(failures):
            chosen.append(int(failures[0]))
        successes = np.flatnonzero((y_test == class_id) & (y_pred == y_test))
        if len(successes):
            chosen.append(int(successes[0]))
    panels = []
    for idx in chosen[:9]:
        heatmap, explained = gradcam_heatmap(model, x_test[idx])
        panels.append(
            {
                "image": x_test[idx],
                "overlay": overlay_heatmap(x_test[idx], heatmap),
                "true_id": int(y_test[idx]),
                "pred_id": int(y_pred[idx]),
                "explained_id": explained,
            }
        )
    plot_gradcam_examples(panels, results_dir / "gradcam_examples.png")
    # Machine-readable record of which examples were explained.
    record = [
        {
            "test_index": int(idx),
            "true_class": int(y_test[idx]),
            "true_name": CLASS_NAMES[int(y_test[idx])],
            "predicted_class": int(y_pred[idx]),
            "predicted_name": CLASS_NAMES[int(y_pred[idx])],
            "correct": bool(y_pred[idx] == y_test[idx]),
        }
        for idx in chosen[:9]
    ]
    with (results_dir / "gradcam_examples.json").open("w") as fh:
        json.dump(record, fh, indent=2)


def _export_onnx_and_check_parity(
    model: keras.Model,
    sample: np.ndarray,
    results_dir: Path,
    results: dict,
) -> None:
    """Export best model to ONNX; record max |Keras-ONNX| probability diff."""
    try:
        from gtsrb.onnx_export import export_to_onnx, onnx_predict_probabilities

        onnx_path = export_to_onnx(
            results_dir / "best_model.keras", results_dir / "best_model.onnx"
        )
        keras_probabilities = model.predict(sample, verbose=0)
        onnx_probabilities = onnx_predict_probabilities(onnx_path, sample)
        max_diff = float(np.max(np.abs(keras_probabilities - onnx_probabilities)))
        results["onnx"] = {
            "file": "results/best_model.onnx",
            "parity_sample_images": int(len(sample)),
            "max_abs_probability_diff": max_diff,
        }
        print(f"ONNX exported; parity max diff on {len(sample)} images: {max_diff:.2e}")
    except ImportError as exc:  # optional extra not installed
        results["onnx"] = {"skipped": f"optional onnx extra unavailable: {exc}"}
        print(f"ONNX export skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Epochs per seed (default: 25, as in the reported results)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Seeds for the multi-seed evaluation (default: 42 1 7)",
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--no-48-ablation", action="store_true")
    parser.add_argument(
        "--ablation-epochs",
        type=int,
        default=20,
        help="Epochs for the 48x48 ablation (default: 20, as reported)",
    )
    args = parser.parse_args()
    train(
        args.data_dir,
        args.results_dir,
        args.epochs,
        args.batch_size,
        tuple(args.seeds),
        args.image_size,
        with_tta=not args.no_tta,
        with_48_ablation=not args.no_48_ablation,
        ablation_epochs=args.ablation_epochs,
    )


if __name__ == "__main__":
    main()
