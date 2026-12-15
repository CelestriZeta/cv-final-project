import unittest

import numpy as np
import torch

from finetune import LowRank, indices, pooled, subset, substitute
from token_cache import sample


class FineTuneTests(unittest.TestCase):
    def test_phases_partition(self):
        tokens = torch.arange(202).reshape(2, 101, 1)
        groups = [subset(tokens, i) for i in range(4)]
        for part in groups:
            torch.testing.assert_close(part[:, 0], tokens[:, 0])
        patches = torch.cat([g[:, 1:] for g in groups], 1)
        torch.testing.assert_close(patches.sort(dim=1).values, tokens[:, 1:])

    def test_merge_adapter(self):
        x = torch.randn(3, 4, 10)
        layer = LowRank(torch.nn.Linear(10, 6), rank=2)
        torch.testing.assert_close(layer(x), layer.base(x))
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertGreater(layer.up.weight.grad.abs().max().item(), 0.)
        with torch.no_grad():
            layer.up.weight.normal_(0, .1)
        expected = layer(x)
        torch.testing.assert_close(layer.merged()(x), expected)

    def test_tokens_are_cell_centres(self):
        hidden = torch.arange(901).reshape(1, 901, 1)
        out = sample(hidden)
        self.assertEqual(out.shape, (1, 101, 1))
        self.assertEqual(out.flatten()[:4].tolist(), [0, 32, 35, 38])
        self.assertEqual(out[0, -1].item(), 869)
        with self.assertRaises(ValueError):
            sample(hidden[:, :-1])

    def test_block_replacement_and_grad(self):
        for block in (6, 12):
            x = torch.randn(2, 9864)
            h = torch.randn(2, 101, 768, requires_grad=True)
            y = substitute(x, pooled(h), block)
            start = (block//3-1)*2304
            self.assertEqual(y.shape, x.shape)
            torch.testing.assert_close(x[:, :start], y[:, :start])
            torch.testing.assert_close(x[:, start+2304:], y[:, start+2304:])
            torch.testing.assert_close(y[:, start:start+768], h[:, 0])
            torch.testing.assert_close(y[:, start+768:start+1536], h[:, 1:].mean(1))
            y.mean().backward()
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertGreater(h.grad.abs().sum().item(), 0)

    def test_all_views_excluded(self):
        mask = np.array([True, False, False, True])
        train = indices(mask, 3).tolist()
        self.assertEqual(train, [0, 3, 4, 7, 8, 11])
        self.assertFalse(set(train).intersection(indices(~mask, 2).tolist()))
