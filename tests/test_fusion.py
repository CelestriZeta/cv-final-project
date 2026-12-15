import unittest
from types import SimpleNamespace

import numpy as np
import cv2
import torch
from contextlib import redirect_stdout
from io import StringIO

from confirm_fusion import comparison
from crosscheck import grouped_interval, strata
from deep_features import decode, extra_view, tokens
from kernel_probe import fit_gate, kernel_scores, normalized, routed
from refine import heads
from scale_probe import features
from fusion import Head, average, paired_delta, report, weighted_scales
from probe_heads import select


class FusionTests(unittest.TestCase):
    def test_route_endpoints(self):
        raw = np.zeros((10, 3))
        gate = fit_gate(raw, raw+1)
        self.assertGreater(gate.predict_proba(raw+1)[0, 1], gate.predict_proba(raw)[0, 1])
        scores = routed(np.array([0., 1.]), .2, .4, .6, 1.)
        np.testing.assert_allclose(scores["routed"], [.2, .4])
        np.testing.assert_allclose(scores["light_routed"], [.2, .2])
        np.testing.assert_allclose(scores["simple_routed"], [.2, .6])

    def test_native_crop(self):
        bgr = np.random.default_rng(10).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        raw = cv2.imencode(".png", bgr)[1].tobytes()
        actual = decode((raw, "full", 0, 504), crop=True)
        np.testing.assert_array_equal(actual, bgr[4:-4, 4:-4, ::-1])
        with self.assertRaises(ValueError):
            decode((raw, "full", 0, 518), crop=True)

    def test_training_views(self):
        image = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for i in range(8):
            np.testing.assert_array_equal(extra_view(image, i), extra_view(image, i))
        with self.assertRaises(ValueError):
            heads({}, "504_", True, training=("train",))

    def test_scale_difference(self):
        x = np.array([[2., 3.]])
        np.testing.assert_array_equal(features(x, 2*x, "delta"), x)
        np.testing.assert_array_equal(features(x, 2*x, "joint"), [[4., 6., 2., 3.]])
        with self.assertRaises(ValueError):
            features(x, x[:, :1], "joint")

    def test_kernel_training_statistics_and_solve(self):
        x = torch.randn(8, 24, generator=torch.Generator().manual_seed(5))
        z = x[:2]
        train, target = normalized(x, z)
        torch.testing.assert_close(train[:2], target)
        torch.testing.assert_close(train.norm(dim=1), torch.ones(8))
        y = torch.arange(8) % 2
        actual = kernel_scores(x, z, y)
        gram, cross = train @ train.T, target @ train.T
        for name, weight in [("cosine", 0.), ("quadratic", .25)]:
            coef = torch.linalg.solve(gram + weight*gram.square() + .05*torch.eye(8), 2*y.float()-1)
            wanted = (5*((cross+weight*cross.square()) @ coef)).sigmoid()
            np.testing.assert_allclose(actual[name], wanted.numpy(), atol=1e-6)

    def test_weighted_scales(self):
        np.testing.assert_allclose(weighted_scales(*np.eye(3)), [.4, .2, .4])

    def test_cluster_interval(self):
        groups = np.array([0, 0, 0, 1])
        mean, lower, upper = grouped_interval(np.array([1., 1., 1., -1.]), groups)
        self.assertEqual((mean, lower, upper), (.5, -1., 1.))

    def test_feature_slice(self):
        data = torch.arange(4608).reshape(1, -1)
        self.assertEqual(select(data, "patch").shape, (1, 3072))
        torch.testing.assert_close(select(data, "early"), data[:, :2304])
        torch.testing.assert_close(select(data, "cls")[:, 384], data[:, 1152])

    def test_strata_partition(self):
        values = np.array([7, 2, 3, 1, 7, 4, 5, 2])
        groups = strata(values)
        self.assertEqual([len(g) for g in groups], [2]*4)
        joined = np.concatenate(groups)
        np.testing.assert_array_equal(np.sort(joined), np.arange(8))
        np.testing.assert_array_equal(values[joined], np.sort(values))

    def test_scale_and_rgb(self):
        bgr = np.full((512, 512, 3), (100, 80, 20), dtype=np.uint8)
        raw = cv2.imencode(".png", bgr)[1].tobytes()
        for size in (224, 336, 504):
            image = decode((raw, "full", 0, size))
            self.assertEqual(image.shape, (size, size, 3))
            np.testing.assert_array_equal(image[0, 0], [20, 80, 100])

    def test_reference_and_image_weighting(self):
        rows = [("a", 0), ("b", 1)]
        views = {"full": rows, "jpeg": rows, "blur": rows[:1]}
        old = {"full": [.1, .8], "jpeg": [.9, .9], "blur": [.1]}
        new = {**old, "jpeg": [.1, .9]}
        scores = {n: {k: np.array(v) for k, v in d.items()}
                  for n, d in [("new", new), ("old", old)]}
        with redirect_stdout(StringIO()):
            results = report(scores, views, reference_name="old")
        self.assertEqual(results["old"]["joint"], .875)
        self.assertEqual(results["new"]["delta_ci"][0], .125)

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
