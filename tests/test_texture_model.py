import unittest

import cv2
import numpy as np
import pandas as pd

from distribution import features
from stress import extract, paired_rows, transform
from texture_model import augmented, columns, descriptors


class TextureModelTests(unittest.TestCase):
    def test_extraction_matches_clean_cache(self):
        image = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        expected = features(cv2.imencode(".png", image)[1].tobytes())
        actual = extract(image)
        self.assertEqual(len(actual), 168)
        for key, value in actual.items():
            np.testing.assert_allclose(value, expected[key], rtol=1e-5, atol=1e-7)

    def test_transforms_are_reproducible(self):
        image = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for kind in ("jpeg", "resize", "blur", "chain", "mixed", "double"):
            processed = transform(image, kind, 42)
            self.assertEqual(image.shape, processed.shape)
            self.assertFalse(np.array_equal(image, processed))
            np.testing.assert_array_equal(processed, transform(image, kind, 42))

    def test_disjoint_stress_sets(self):
        rows = [(str(i), i % 2) for i in range(1600)]
        first, second = paired_rows(rows), paired_rows(rows, True)
        self.assertEqual(len(first), 400)
        self.assertEqual(len(second), 1200)
        self.assertFalse(set(first) & set(second))
        self.assertEqual(set(first + second), set(rows))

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
