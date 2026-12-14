"""Run the five-fold texture baseline directly from train.zip."""

import argparse
import io
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ai_detection.data import DATA_DIR, sample_training
from ai_detection.features import image_features


def fold_scores(x, y):
    scores = []
    for indices in np.split(np.arange(len(y)), 5):
        val = np.zeros(len(y), dtype=bool)
        val[indices] = True
        train = x[~val]
        std = train.std(axis=0)
        normalized = (x - train.mean(axis=0)) / np.where(std == 0, 1, std)
        design = np.c_[normalized, np.ones(len(y))]
        fit = design[~val]
        weights = np.linalg.solve(
            fit.T @ fit + np.eye(fit.shape[1]), fit.T @ (2 * y[~val] - 1)
        )
        scores.append(int(((design[val] @ weights > 0) == y[val]).sum()))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_class <= 0 or args.per_class % 5:
        parser.error("--per-class must be a positive multiple of 5")

    paths, labels = sample_training(DATA_DIR / "train_labels.csv", args.per_class, args.seed)
    rows = []
    with ZipFile(DATA_DIR / "train.zip") as archive:
        for path in paths:
            with Image.open(io.BytesIO(archive.read(path))) as image:
                rows.append(image_features(image))

    x = np.asarray(rows)
    for name, features in zip(("brightness", "texture512", "texture224"), np.split(x, [2, 8], axis=1)):
        scores = fold_scores(features, labels)
        print(name, scores, sum(scores) / len(labels))


if __name__ == "__main__":
    main()
