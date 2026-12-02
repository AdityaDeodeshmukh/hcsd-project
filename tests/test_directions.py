"""Direction fitting and W+ editing on synthetic data. No model weights needed."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcsd_project.directions import edit_wplus, mean_diff_direction


class DirectionTests(unittest.TestCase):
    def test_recovers_planted_direction(self) -> None:
        rng = np.random.RandomState(0)
        w = rng.randn(2000, 16)
        true = np.zeros(16)
        true[3] = 1.0
        scores = w @ true + 0.1 * rng.randn(2000)
        d_hat, sigma = mean_diff_direction(w, scores, frac=0.1)
        self.assertAlmostEqual(float(np.linalg.norm(d_hat)), 1.0, places=5)
        self.assertGreater(float(d_hat @ true), 0.95)
        self.assertGreater(sigma, 0.0)

    def test_rejects_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            mean_diff_direction(np.zeros((5, 4)), np.zeros(4))

    def test_edit_touches_only_chosen_layers(self) -> None:
        w = torch.zeros(2, 4)
        d = np.array([1.0, 0.0, 0.0, 0.0])
        wplus = edit_wplus(w, d, sigma=2.0, alpha=1.5, layers=(1, 3), num_ws=5)
        self.assertEqual(tuple(wplus.shape), (2, 5, 4))
        self.assertTrue(torch.all(wplus[:, 1:3, 0] == 3.0))
        self.assertTrue(torch.all(wplus[:, [0, 3, 4]] == 0.0))

    def test_alpha_zero_is_identity(self) -> None:
        w = torch.randn(3, 4)
        wplus = edit_wplus(w, np.ones(4) / 2, sigma=1.0, alpha=0.0, layers=(0, 5), num_ws=5)
        self.assertTrue(torch.equal(wplus, w[:, None, :].repeat(1, 5, 1)))


if __name__ == "__main__":
    unittest.main()