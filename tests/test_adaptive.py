import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from adaptive_lora import Experts
from deep_features import detail_view
from finetune import partition
from ft_audit import sharpen, tone


class AdaptiveTests(unittest.TestCase):
    def test_perturbations(self):
        x = np.random.default_rng(11).integers(256, size=(512, 512, 3), dtype=np.uint8)
        for fn in (detail_view, tone, sharpen):
            result = fn(x, 1)
            self.assertEqual(x.shape, result.shape)
            self.assertEqual(result.dtype, x.dtype)
            np.testing.assert_array_equal(result, fn(x, 1))
            self.assertFalse(np.array_equal(result, fn(x, 2)))

    @patch("pandas.read_csv")
    def test_saturation_by_path(self, read):
        read.return_value = pd.DataFrame({"path": list("abdc"), "saturation": [1, 3, 4, 2]})
        rows = [(p, 1) for p in "abcd"]
        fold, group = partition("saturation", rows)
        np.testing.assert_array_equal(fold, [0, 2, 1, 3])
        np.testing.assert_array_equal(group, np.arange(4))
        read.return_value.loc[0, "saturation"] = np.nan
        with self.assertRaises(ValueError):
            partition("saturation", rows)

    def test_routes(self):
        model = Experts().eval()
        # Three limiting cases: clean residual, processed visual and WebP.
        with patch.object(model.clean, "forward", return_value=torch.tensor([80., -80., 80.])), \
             patch.object(model.raw, "forward", return_value=torch.full((3,), 80.)), \
             patch.object(model.early, "forward", return_value=torch.full((3,), -80.)):
            codec = lambda x: torch.tensor([[-80., 0.], [-80., 0.], [80., -80.]])
            actual = model(torch.zeros(3, 9864), torch.full((3,), .5), codec)
        torch.testing.assert_close(actual, torch.tensor([.7, .3, .125]))
