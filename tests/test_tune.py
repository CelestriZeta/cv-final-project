import unittest
from unittest.mock import patch

import numpy as np
import torch

from compact_fusion import BlockHead, restore
from compact_tune import train_views
from deep_features import soft_view


class TuneTests(unittest.TestCase):
    def test_soft_view(self):
        x = np.random.default_rng(5).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        original = x.copy()
        for i in (1, 4, 10):
            out = soft_view(x, i)
            self.assertEqual(out.shape, x.shape)
            np.testing.assert_array_equal(soft_view(x, i), out)
        np.testing.assert_array_equal(x, original)
        self.assertFalse(np.array_equal(soft_view(x, 0), soft_view(x, 1)))

    def test_view_alignment(self):
        x = torch.arange(8).view(4, 2, 1)
        y = torch.tensor([0., 1.])
        for mode, expected in [("original", [0, 1, 2]), ("replace", [0, 1, 3]),
                               ("soft", [0, 1, 2, 3]), ("repeat", [0, 1, 2, 3, 1])]:
            with patch("compact_tune.train") as call:
                train_views(x, y, mode, 42)
                rows, labels = call.call_args.args[:2]
                torch.testing.assert_close(rows, x[expected].flatten(0, 1))
                torch.testing.assert_close(labels, y.repeat(len(expected)))

    def test_block_reload(self):
        x = torch.randn(3, 9864)
        model = BlockHead(9864).eval()
        bundle = dict(mode="norm_42", block_norm=True, states=[model.state_dict()])
        restored = restore(bundle)[0].cpu()
        torch.testing.assert_close(model(x), restored(x))
        self.assertTrue(torch.isfinite(restored(torch.zeros_like(x))).all())

    def test_select_keeps_jpeg_and_blur(self):
        x = torch.arange(16.).view(4, 4, 1)
        y = torch.arange(4) % 2
        original = x.clone()
        with patch("compact_tune.train") as call:
            train_views(x, y, "select", 42, torch.tensor([3, 1, 0, 2]))
            rows, labels = call.call_args.args[:2]
        torch.testing.assert_close(rows[-4:, 0], torch.tensor([12., 9., 14., 11.]))
        torch.testing.assert_close(y.repeat(3), labels)
        torch.testing.assert_close(x, original)
