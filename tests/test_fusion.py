import unittest
from types import SimpleNamespace

import numpy as np
import torch

from confirm_fusion import comparison
from deep_features import tokens
from fusion import Head, average, paired_delta


class FusionTests(unittest.TestCase):
    def test_pooling_excludes_cls_from_patch_statistics(self):
        hidden = torch.tensor([[[10.], [1.], [3.]]])
        def fake(**kwargs):
            return SimpleNamespace(hidden_states=[hidden]*13)
        result = tokens(fake, None)
        torch.testing.assert_close(result, torch.tensor([[10., 2., 1.]]).repeat(1, 4))

    def test_head_reload(self):
        model = Head(4).eval()
        model.mean.fill_(2.)
        model.scale.fill_(3.)
        other = Head(4).eval()
        other.load_state_dict(model.state_dict())
        x = torch.randn(5, 4)
        torch.testing.assert_close(other(x), model(x))

    def test_average_probability(self):
        values = average([{"v": np.array([.1, .8])}, {"v": np.array([.6, .4])}])
        np.testing.assert_allclose(values["v"], [.35, .6])

    def test_paired_comparison(self):
        report = comparison(np.array([0, 1, 1]), np.array([.8, .4, .6]), np.array([.1, .8, .3]))
        self.assertEqual((report["gained"], report["lost"]), (2, 1))
        self.assertAlmostEqual(report["delta_ci"][0], 1/3)
        np.testing.assert_equal(paired_delta(np.zeros(12)), [0, 0, 0])
