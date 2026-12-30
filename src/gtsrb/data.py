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


def _load_image(path: Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def track_id_from_filename(filename: str, class_id: int) -> int:
    """Parse the video-track ID encoded in an official training filename.

    Official training files are named ``<track>_<frame>.ppm`` within each
    class folder (e.g. ``00007_00012.ppm`` is frame 12 of track 7), and every
    track contains 30 frames (one track has 29). The returned group ID is
    globally unique across classes.
    """
    track = int(Path(filename).stem.split("_")[0])
    return class_id * 100_000 + track


def load_official_train(
    root: Path, image_size: int = IMAGE_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Load the official training set (39,209 images, folder = class ID)."""
    x, y, _ = load_official_train_with_groups(root, image_size=image_size)
    return x, y


def load_official_train_with_groups(
    root: Path, image_size: int = IMAGE_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load official training images with labels and video-track group IDs.

    Returns ``(x, y, groups)`` where ``groups[i]`` identifies the video
    track image ``i`` came from (1,307 tracks of 30 frames each). Use the
    groups with :func:`track_aware_split` so near-duplicate frames of the
    same physical sign never appear on both sides of the split.
    """
    images_dir = root / "Final_Training" / "Images"
    paths: list[Path] = []
    labels: list[int] = []
    groups: list[int] = []
    for class_id in range(NUM_CLASSES):
        class_dir = images_dir / f"{class_id:05d}"
        class_paths = sorted(class_dir.glob("*.ppm"))
        if not class_paths:
            raise RuntimeError(f"No training images found in {class_dir}")
        paths.extend(class_paths)
        labels.extend([class_id] * len(class_paths))
        groups.extend(track_id_from_filename(p.name, class_id) for p in class_paths)
    x = np.stack([_load_image(p, image_size) for p in paths])
    y = np.asarray(labels, dtype=np.int64)
    return x, y, np.asarray(groups, dtype=np.int64)


def load_official_test(
    root: Path, image_size: int = IMAGE_SIZE
) -> tuple[np.ndarray, np.ndarray]:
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
    x = np.stack([_load_image(p, image_size) for p in paths])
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


def track_aware_split_indices(
    y: np.ndarray,
    groups: np.ndarray,
    val_fraction: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Train/validation indices with no video track on both sides.

    Within each class, whole tracks are shuffled (seeded) and assigned to
    validation until the per-class validation target is reached as closely
    as whole 30-frame tracks allow, keeping the split approximately
    stratified. This removes the near-duplicate-frame leakage of a random
    split: frames of one physical sign are almost identical, so a random
    split makes validation accuracy optimistic.
    """
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []
    for class_id in np.unique(y):
        class_mask = y == class_id
        class_groups = np.unique(groups[class_mask])
        rng.shuffle(class_groups)
        target = round(int(class_mask.sum()) * val_fraction)
        val_groups: list[int] = []
        val_count = 0
        for group in class_groups:
            group_size = int((groups == group).sum())
            # Add whole tracks while doing so moves the validation count
            # closer to the per-class target (tracks are 30 frames, so the
            # achieved fraction is approximate by construction).
            if val_groups and abs(target - (val_count + group_size)) > abs(
                target - val_count
            ):
                break
            val_groups.append(int(group))
            val_count += group_size
        is_val = class_mask & np.isin(groups, val_groups)
        val_idx.append(np.flatnonzero(is_val))
        train_idx.append(np.flatnonzero(class_mask & ~is_val))
    train_arr = np.concatenate(train_idx)
    val_arr = np.concatenate(val_idx)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


def track_aware_split(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    val_fraction: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track-aware train/validation split; see :func:`track_aware_split_indices`."""
    train_idx, val_idx = track_aware_split_indices(y, groups, val_fraction, seed)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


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
