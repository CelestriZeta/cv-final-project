import unittest
from unittest.mock import patch

import numpy as np
import torch

from codec_head import combine, train_head
from codec_router import Router
from deep_features import codec_view
from ft_audit import noisy_jpeg, reencode


class CodecTests(unittest.TestCase):
    def test_gate_preserves_base_and_caps_expert(self):
        model = Router(3).eval()
        logits = torch.tensor([[-20., 20.], [0., 20.], [20., 20.]])
        with patch.object(model, "forward", return_value=logits):
            p = model.route(torch.zeros(3, 3), torch.full((3,), .2))
        torch.testing.assert_close(p, torch.tensor([.2, .2, .8]))

    def test_deterministic_views(self):
        img = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for fn in (codec_view, noisy_jpeg, reencode):
            out = fn(img, 7)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, img.dtype)
            np.testing.assert_array_equal(out, fn(img, 7))
            self.assertFalse(np.array_equal(out, fn(img, 8)))

    def test_paired_training(self):
        x = torch.arange(15).reshape(5, 3, 1)
        y = torch.tensor([1., 0., 0.])
        with patch("codec_head.fit") as fit:
            train_head(x, y, np.array([True, False, True]), 4, 42)
        features, target, seed = fit.call_args.args
        self.assertEqual(features.flatten().tolist(), [0, 2, 3, 5, 6, 8, 9, 11])
        self.assertEqual(target.tolist(), [1., 0.] * 4)
        self.assertEqual(seed, 42)

    def test_score_checks(self):
        np.testing.assert_allclose(combine(np.array([.1]), np.array([.7])), [.4])
        for bad in (np.array([np.nan]), np.zeros((1, 1))):
            with self.assertRaises(ValueError):
                combine(np.ones(1), bad)
