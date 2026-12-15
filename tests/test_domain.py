import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from domain_probe import baseline, hybrid, variants
from residual_features import describe


class DomainTests(unittest.TestCase):
    def test_residual_is_local_and_finite(self):
        x = torch.full((2, 3, 64, 64), 20.)
        x[1, 1, 16:32, :] = 100.
        values = describe(x)
        self.assertEqual(values.shape, (2, 324))
        self.assertTrue(torch.isfinite(values).all())
        self.assertLess(values[0].abs().max().item(), 1e-4)
        self.assertGreater(values[1].abs().max().item(), .01)
        torch.testing.assert_close(values[:1], describe(x[:1]))

    def test_blend_weights(self):
        np.testing.assert_allclose(hybrid(*np.eye(5)), [.15, .10, .20, .40, .15])
        components = np.eye(4)
        out = variants(*components, "base_336")
        np.testing.assert_allclose(out["weighted"], [.4, .2, .4, 0.])
        np.testing.assert_allclose(out["add"], [.28, .14, .28, .30])
        np.testing.assert_allclose(out["split_deep"], [.4, .1, .2, .3])
        np.testing.assert_allclose(out["replace_low"], [.4, 0, .4, .2])
        residual = variants(*components, "residual")
        np.testing.assert_allclose(residual["split_texture"], [.2, .2, .4, .2])

    def test_reject_misaligned_or_leaking_folds(self):
        rows = [("a", 1), ("b", 0), ("c", 1), ("d", 0)]
        with tempfile.TemporaryDirectory() as folder, patch("domain_probe.ROOT", Path(folder)):
            def write(groups):
                np.savez(Path(folder)/"baseline_visual.npz", paths=list("abcd"), labels=[1, 0, 1, 0],
                         parts=np.ones((3, 2, 4)), fold=np.arange(4), groups=groups)
            write(np.arange(4))
            baseline("visual", rows)
            with self.assertRaises(ValueError):
                baseline("visual", rows[::-1])
            write([0, 1, 0, 2])
            with self.assertRaises(ValueError):
                baseline("visual", rows)
