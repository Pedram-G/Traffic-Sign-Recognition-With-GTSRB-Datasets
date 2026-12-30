"""Metric tests on hand-checkable synthetic predictions."""

import numpy as np

from gtsrb.classes import NUM_CLASSES
from gtsrb.evaluate import classification_report, confusion_matrix


def test_confusion_matrix_shape_and_counts():
    y_true = np.array([0, 0, 1, 42])
    y_pred = np.array([0, 1, 1, 42])
    cm = confusion_matrix(y_true, y_pred)
    assert cm.shape == (NUM_CLASSES, NUM_CLASSES)
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm[42, 42] == 1
    assert cm.sum() == 4


def test_classification_report_perfect():
    y = np.arange(NUM_CLASSES)
    report = classification_report(y, y)
    assert report["accuracy"] == 1.0
    assert report["macro_avg"]["f1"] == 1.0
    assert len(report["per_class"]) == NUM_CLASSES
    assert report["per_class"][14]["class_name"] == "Stop"


def test_classification_report_known_errors():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1])
    report = classification_report(y_true, y_pred)
    class0 = report["per_class"][0]
    assert class0["recall"] == 0.75
    assert class0["precision"] == 1.0
    assert class0["support"] == 4
