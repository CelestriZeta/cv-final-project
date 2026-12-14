import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_detection.models.detector import Detector, TexturePool
from evaluate import summarize
from ai_detection.split import partition
from train import epoch


class TrainingTests(unittest.TestCase):
    def test_group_split(self):
        hashes = [1 << (i * 6) for i in range(20)]
        hashes = [x * 63 for x in hashes]
        hashes[1] = hashes[0] ^ 1
        labels = [0] * 10 + [1] * 10
        val, groups = partition(labels, hashes)
        self.assertEqual(groups, 19)
        self.assertEqual(0 in val, 1 in val)
        self.assertEqual(sorted(labels[i] for i in val), [0, 0, 1, 1])
        self.assertEqual((val, groups), partition(labels, hashes))

    def test_modes(self):
        x = torch.rand(2, 3, 64, 64)
        for mode in ("rgb", "residual", "dual", "compact"):
            with self.subTest(mode=mode):
                model = Detector(mode)
                output = model(x)
                self.assertEqual(output.shape, (2,))
                output.sum().backward()
                for branch in (model.rgb, model.detail):
                    if branch is not None:
                        grad = next(branch.parameters()).grad
                        self.assertTrue(torch.isfinite(grad).all())

    def test_texture_pool(self):
        x = torch.tensor([[[[0., 2.]], [[1., 1.]]]], requires_grad=True)
        out = TexturePool()(x)
        torch.testing.assert_close(out, torch.tensor([[1., 1., 1., .001]]))
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_report(self):
        report = summarize(torch.tensor([-1., 0., 2., -3., 1.]), torch.tensor([0, 1, 0, 1, 1]))
        self.assertEqual(report["matrix"], [[1, 1], [1, 2]])
        self.assertAlmostEqual(report["ai"]["f1"], 2 / 3)
        self.assertEqual(report["confidence_from_0.9"], {"n": 1, "errors": 1})

    def test_confusion(self):
        data = TensorDataset(torch.tensor([-1., 0., 2., -3., 1.]), torch.tensor([0, 1, 0, 1, 1]))
        result = epoch(nn.Identity(), DataLoader(data, batch_size=2), "cpu")
        self.assertEqual(result["accuracy"], 0.6)
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 2])
