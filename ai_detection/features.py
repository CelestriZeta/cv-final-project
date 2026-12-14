"""Grayscale statistics for the texture baseline."""

import numpy as np
from PIL import Image


def texture(a):
    center = a[1:-1, 1:-1]
    # Separable smoothing kernel [1, 2, 1] / 4 on each axis.
    edges = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    smooth = (
        4 * center + 2 * edges + a[:-2, :-2] + a[2:, 2:] + a[:-2, 2:] + a[2:, :-2]
    ) / 16
    values = []
    for response in (np.diff(a, axis=0), np.diff(a, axis=1), center - smooth):
        magnitude = np.abs(response)
        values.extend([magnitude.mean(), magnitude.std()])
    return values


def image_features(image):
    gray = image.convert("L")
    full = np.asarray(gray, dtype=float)
    small = gray.resize((224, 224), Image.Resampling.BILINEAR)
    return [full.mean(), full.std()] + texture(full) + texture(np.asarray(small, dtype=float))
