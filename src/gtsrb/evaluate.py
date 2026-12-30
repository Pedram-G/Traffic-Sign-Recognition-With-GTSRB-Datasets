"""Evaluation metrics: per-class report and confusion matrix (NumPy only)."""

from __future__ import annotations

import numpy as np

from gtsrb.classes import CLASS_NAMES, NUM_CLASSES


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """43x43 confusion matrix; rows = true class, columns = predicted."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-class precision/recall/F1/support plus macro and weighted means."""
    cm = confusion_matrix(y_true, y_pred)
    per_class = []
    for class_id in range(NUM_CLASSES):
        tp = int(cm[class_id, class_id])
        support = int(cm[class_id].sum())
        predicted = int(cm[:, class_id].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        per_class.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        )
    total_support = sum(c["support"] for c in per_class)
    macro = {
        key: round(float(np.mean([c[key] for c in per_class])), 4)
        for key in ("precision", "recall", "f1")
    }
    weighted = {
        key: round(
            float(sum(c[key] * c["support"] for c in per_class) / total_support),
            4,
        )
        for key in ("precision", "recall", "f1")
    }
    accuracy = float((y_true == y_pred).mean())
    return {
        "accuracy": round(accuracy, 4),
        "macro_avg": macro,
        "weighted_avg": weighted,
        "per_class": per_class,
    }
