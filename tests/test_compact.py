import unittest
from unittest.mock import patch

import numpy as np
import torch

from compact_fusion import AdaptiveHead, adaptive_fit, features, paired, restore
from deep_features import spatial_rms
from fusion import Head


class CompactTests(unittest.TestCase):
    def test_patch_differences(self):
        grid = torch.tensor([[[0.], [3.], [4.], [7.]]])
        torch.testing.assert_close(spatial_rms(grid, 2), torch.tensor([[12.5**.5]]))
        torch.testing.assert_close(spatial_rms(grid+6, 2), spatial_rms(grid, 2))

    def test_drop_only_neighbour_statistics(self):
        x = np.arange(2*4*4*768).reshape(2, -1)
        with patch("compact_fusion.read", return_value=x), patch("pathlib.Path.exists", return_value=False):
            plain = features("full", [], "plain")
        self.assertEqual(plain.shape, (2, 9216))
        np.testing.assert_array_equal(plain[:, 2304:4608], x[:, 3072:5376])

    def test_misaligned_training_rows(self):
        with self.assertRaises(ValueError):
            paired({"train": [("x", 1)], "mixed": [("y", 0)]}, "plain")
        with self.assertRaises(ValueError):
            adaptive_fit(torch.zeros(2, 650), torch.tensor([0., 1.]), 42)

    def test_checkpoint_roundtrip(self):
        x = torch.randn(4, 650)
        for cls, mode in [(Head, "joint"), (AdaptiveHead, "adaptive")]:
            original = cls(650).eval()
            bundle = {"mode": mode, "states": [original.state_dict()]}
            loaded = restore(bundle)[0].cpu()
            torch.testing.assert_close(original(x), loaded(x))
