"""Download, load and split the official GTSRB dataset.

Methodology note (the headline fix of this project): the official training
set is split into train/validation partitions *before* any augmentation, and
augmentation happens on the fly inside the model on the training partition
only (see :mod:`gtsrb.model`). No augmented image is ever written to disk,
so no augmented copy of a validation or test image can leak into training.
The official test set is used once, for final evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from gtsrb.classes import NUM_CLASSES

IMAGE_SIZE = 32
SEED = 42

# The original benchmark host (benchmark.ini.rub.de) no longer serves the
# archives directly; the ERDA public archive below is the long-standing
# mirror of the official GTSRB release used by several dataset libraries.
ARCHIVE_BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": (
        "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c"
    ),
    "GTSRB_Final_Test_Images.zip": (
        "48ba6fab7e877eb64eaf8de99035b0aaecfbc279bee23e35deca4ac1d0a837fa"
    ),
    "GTSRB_Final_Test_GT.zip": (
        "f94e5a7614d75845c74c04ddb26b8796b9e483f43541dd95dd5b726504e16d6d"
    ),
}

EXPECTED_TRAIN_IMAGES = 39_209
EXPECTED_TEST_IMAGES = 12_630


def download_dataset(data_dir: Path) -> Path:
    """Download and extract the official GTSRB archives into ``data_dir``.

    Returns the extracted ``GTSRB`` directory. Existing verified archives
    are reused; the training archive is checked against its known SHA-256.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, sha256 in ARCHIVES.items():
        archive = data_dir / filename
        if not archive.exists():
            print(f"Downloading {filename} ...")
            urllib.request.urlretrieve(f"{ARCHIVE_BASE}/{filename}", archive)
        if sha256 is not None:
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {filename}: {digest} != {sha256}"
                )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    root = data_dir / "GTSRB"
    if not root.is_dir():
        raise RuntimeError(f"Expected extracted dataset at {root}")
    return root


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def load_official_train(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the official training set (39,209 images, folder = class ID)."""
    images_dir = root / "Final_Training" / "Images"
    paths: list[Path] = []
    labels: list[int] = []
    for class_id in range(NUM_CLASSES):
        class_dir = images_dir / f"{class_id:05d}"
        class_paths = sorted(class_dir.glob("*.ppm"))
        if not class_paths:
            raise RuntimeError(f"No training images found in {class_dir}")
        paths.extend(class_paths)
        labels.extend([class_id] * len(class_paths))
    x = np.stack([_load_image(p) for p in paths])
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def load_official_test(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the official test set (12,630 images, labels from GT CSV)."""
    images_dir = root / "Final_Test" / "Images"
    gt_csv = images_dir / "GT-final_test.csv"
    if not gt_csv.exists():
        # The GT archive extracts GT-final_test.csv next to the GTSRB folder.
        candidates = list(root.parent.rglob("GT-final_test.csv"))
        if not candidates:
            raise RuntimeError("GT-final_test.csv not found under dataset root")
        gt_csv = candidates[0]
    paths: list[Path] = []
    labels: list[int] = []
    with gt_csv.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            paths.append(images_dir / row["Filename"])
            labels.append(int(row["ClassId"]))
    x = np.stack([_load_image(p) for p in paths])
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def stratified_split(
    x: np.ndarray,
    y: np.ndarray,
    val_fraction: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/validation split with a fixed seed.

    Every class contributes the same fraction to validation, and the two
    partitions are disjoint by construction. This split happens before any
    augmentation; augmentation is applied later, on the fly, to the training
    partition only.
    """
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []
    for class_id in np.unique(y):
        idx = np.flatnonzero(y == class_id)
        rng.shuffle(idx)
        n_val = max(1, round(len(idx) * val_fraction))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train_idx_arr = np.concatenate(train_idx)
    val_idx_arr = np.concatenate(val_idx)
    rng.shuffle(train_idx_arr)
    rng.shuffle(val_idx_arr)
    return x[train_idx_arr], y[train_idx_arr], x[val_idx_arr], y[val_idx_arr]


def class_weights(y: np.ndarray) -> dict[int, float]:
    """Inverse-frequency class weights (GTSRB classes are imbalanced ~10:1)."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    weights = len(y) / (NUM_CLASSES * counts)
    return {int(i): float(w) for i, w in enumerate(weights)}


def main() -> None:
    """CLI: download the dataset into ./data (never committed to git)."""
    root = download_dataset(Path("data"))
    print(f"Dataset ready at {root}")


if __name__ == "__main__":
    main()
