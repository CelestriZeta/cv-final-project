import unittest

import cv2
import numpy as np
import pandas as pd

from distribution import features
from texture_model import augmented, columns, descriptors


class TextureModelTests(unittest.TestCase):
    def test_flat_and_metadata(self):
        ok, data = cv2.imencode(".png", np.full((512, 512, 3), 80, np.uint8))
        self.assertTrue(ok)
        stats = features(data.tobytes())
        self.assertEqual(stats["flat512"], 1)
        frame = pd.DataFrame([stats])
        base = descriptors(frame)
        altered = descriptors(frame.assign(kb=1, path="a", label=1, split="test"))
        pd.testing.assert_frame_equal(base, altered)
        self.assertEqual(base.shape, (1, 200))
        self.assertTrue(np.isfinite(base.values).all())
        full = augmented(frame)
        robust = full[columns(full, "robust")]
        self.assertEqual(robust.shape, (1, 158))
        self.assertTrue(np.isfinite(robust.values).all())
        self.assertTrue(all(n.endswith(("_ratio", "_color")) for n in robust))

    def test_ratio_is_contrast_invariant(self):
        image = np.random.default_rng(42).integers(0, 100, (512, 512), dtype=np.uint8)
        rows = [features(cv2.imencode(".png", image * k)[1].tobytes()) for k in (1, 2)]
        col = descriptors(pd.DataFrame(rows))["s512c0d2mean_ratio"]
        self.assertAlmostEqual(col[0], col[1], places=5)
