import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ai_detection.data import sample_training
from ai_detection.features import image_features
from texture_probe import fold_scores


class ProbeTests(unittest.TestCase):
    def test_constant_image(self):
        features = image_features(Image.new("L", (512, 512), 127))
        self.assertEqual(features, [127] + [0] * 13)

    def test_balanced_sample(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "labels.csv"
            rows = [f"{i % 2},{i}.png" for i in range(20)]
            path.write_text("label,image_path\n" + "\n".join(rows), encoding="utf-8")
            paths, y = sample_training(path, 5, 42)
            self.assertEqual(len(set(paths)), 10)
            self.assertEqual(y.tolist(), [0, 1] * 5)
            self.assertEqual([int(Path(p).stem) % 2 for p in paths], y.tolist())

    def test_separable_data_with_constant_column(self):
        y = np.tile([0, 1], 5)
        self.assertEqual(fold_scores(np.c_[y, np.ones(10)], y), [2] * 5)
