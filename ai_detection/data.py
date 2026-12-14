"""Read training labels without extracting the image archive."""

import csv
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ai_detection"


def sample_training(labels_path, per_class, seed):
    """Interleave the classes so contiguous folds are balanced."""
    groups = {0: [], 1: []}
    with labels_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            groups[int(row["label"])].append(row["image_path"])

    rng = np.random.default_rng(seed)
    samples = [rng.choice(paths, per_class, replace=False) for paths in groups.values()]
    return np.stack(samples, axis=1).ravel(), np.tile([0, 1], per_class)
