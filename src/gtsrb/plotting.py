"""Result figures: training history, confusion matrix, example predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gtsrb.classes import CLASS_NAMES


def plot_training_history(history: dict, path: Path) -> None:
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["accuracy"], label="train")
    axes[0].plot(epochs, history["val_accuracy"], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, history["loss"], label="train")
    axes[1].plot(epochs, history["val_loss"], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    """Row-normalised confusion matrix over the 43 classes."""
    row_sums = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix on the official GTSRB test set (row-normalised)")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(range(len(CLASS_NAMES)), fontsize=7)
    ax.set_yticklabels(
        [f"{i}: {name}" for i, name in enumerate(CLASS_NAMES)], fontsize=7
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example_predictions(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    n: int = 12,
) -> None:
    """Grid of test examples with true/predicted labels (green = correct)."""
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax, image, true_id, pred_id in zip(
        axes.ravel(), images[:n], y_true[:n], y_pred[:n], strict=False
    ):
        ax.imshow(image)
        colour = "green" if true_id == pred_id else "red"
        ax.set_title(
            f"true: {true_id}\npred: {pred_id}",
            fontsize=9,
            color=colour,
        )
        ax.axis("off")
    fig.suptitle("Example predictions on the official test set")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gradcam_examples(panels: list[dict], path: Path) -> None:
    """Grid of Grad-CAM overlays (green title = correct, red = failure)."""
    n = len(panels)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.4 * rows))
    for ax, panel in zip(np.ravel(axes), panels, strict=False):
        ax.imshow(panel["overlay"])
        correct = panel["true_id"] == panel["pred_id"]
        ax.set_title(
            f"true: {panel['true_id']} {CLASS_NAMES[panel['true_id']]}\n"
            f"pred: {panel['pred_id']} {CLASS_NAMES[panel['pred_id']]}",
            fontsize=8,
            color="green" if correct else "red",
        )
        ax.axis("off")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Grad-CAM: correct predictions and weakest-class failures")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
