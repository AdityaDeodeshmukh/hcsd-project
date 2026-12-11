"""Direction fitting and W+ editing on synthetic data. No model weights needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcsd_project.directions import (edit_wplus, fit_directions, mean_diff_direction, orthogonalize, ridge_direction, svm_direction)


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

    def test_orthogonalize_removes_confound(self) -> None:
        d = np.array([1.0, 1.0, 0.0])
        g = np.array([[0.0, 1.0, 0.0]])
        d_hat, kept = orthogonalize(d, g)
        self.assertTrue(np.allclose(d_hat, [1.0, 0.0, 0.0], atol=1e-6))
        self.assertAlmostEqual(kept, 1 / np.sqrt(2), places=5)

    def test_fit_removes_confound_from_attribute(self) -> None:
        rng = np.random.RandomState(1)
        w = rng.randn(4000, 8).astype(np.float32)
        attr = w[:, 0] + w[:, 1]     # attribute score leaks the confound on axis 1
        gender = w[:, 1]
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "w.npy", w)
            (Path(tmp) / "attribute_scores.json").write_text(json.dumps({
                "prompts": [["attr", "not attr"]], "score": "cos_diff", "scores": {"attr": attr.tolist()},
            }))
            res = fit_directions(tmp, confound_scores={"gender": gender})
        raw, clean = res["directions_raw"][0], res["directions"][0]
        self.assertGreater(abs(float(raw[1])), 0.5)        # raw direction mixes in the confound
        self.assertLess(abs(float(clean[1])), 0.05)        # cleaned one does not
        self.assertGreater(float(clean[0]), 0.95)
        self.assertEqual(list(res["confound_names"]), ["gender"])

    def test_fit_without_confounds_keeps_raw(self) -> None:
        rng = np.random.RandomState(2)
        w = rng.randn(500, 4).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "w.npy", w)
            (Path(tmp) / "attribute_scores.json").write_text(json.dumps({
                "prompts": [["a", "b"]], "scores": {"a": w[:, 2].tolist()},
            }))
            res = fit_directions(tmp)
        self.assertTrue(np.allclose(res["directions"], res["directions_raw"]))
        self.assertEqual(res["confound_directions"].shape, (0, 4))

    def test_ridge_recovers_planted_direction(self) -> None:
        rng = np.random.RandomState(3)
        w = rng.randn(3000, 16)
        scores = w[:, 5] + 0.1 * rng.randn(3000)
        d_hat, sigma = ridge_direction(w, scores)
        self.assertGreater(float(d_hat[5]), 0.99)
        self.assertGreater(sigma, 0.0)

    def test_ridge_separates_correlated_confound(self) -> None:
        # Axis 0 is the attribute, axis 1 the confound, and they are correlated in the data
        # (like bangs and young women in FFHQ). The mean difference mixes them, so removing
        # the confound flips the attribute direction; the regression normal does not.
        rng = np.random.RandomState(4)
        n = 6000
        base = rng.randn(n, 6)
        base[:, 1] = 0.8 * base[:, 0] + 0.6 * base[:, 1]
        attr, conf = base[:, 0], base[:, 1]
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "w.npy", base.astype(np.float32))
            (Path(tmp) / "attribute_scores.json").write_text(json.dumps({
                "prompts": [["attr", "not attr"]], "scores": {"attr": attr.tolist()},
            }))
            ridge = fit_directions(tmp, confound_scores={"c": conf}, method="ridge")
            mean = fit_directions(tmp, confound_scores={"c": conf}, method="mean_diff")
        self.assertGreater(float(ridge["directions"][0][0]), 0.95)
        self.assertLess(float(mean["directions"][0][1]), -0.5)   # pushed away from the confound
        self.assertEqual(str(ridge["method"]), "ridge")

    def test_svm_recovers_planted_direction(self) -> None:
        rng = np.random.RandomState(5)
        w = rng.randn(3000, 16)
        scores = w[:, 7] + 0.1 * rng.randn(3000)
        d_hat, sigma = svm_direction(w, scores, top_frac=0.1, bottom_frac=0.1)
        self.assertGreater(float(d_hat[7]), 0.95)   # points towards higher scores
        self.assertAlmostEqual(float(np.linalg.norm(d_hat)), 1.0, places=5)
        self.assertGreater(sigma, 0.0)

    def test_svm_fractions_are_independent(self) -> None:
        rng = np.random.RandomState(6)
        w = rng.randn(1000, 8)
        scores = w[:, 0]
        a, _ = svm_direction(w, scores, top_frac=0.05, bottom_frac=0.3)
        self.assertGreater(float(a[0]), 0.9)
        with self.assertRaises(ValueError):
            svm_direction(w, scores, top_frac=0.0)
        with self.assertRaises(ValueError):
            svm_direction(w, scores, top_frac=0.6, bottom_frac=0.6)

    def test_fit_directions_svm(self) -> None:
        rng = np.random.RandomState(7)
        w = rng.randn(2000, 6).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "w.npy", w)
            (Path(tmp) / "attribute_scores.json").write_text(json.dumps({
                "prompts": [["a", "b"]], "scores": {"a": w[:, 3].tolist()},
            }))
            res = fit_directions(tmp, method="svm", top_frac=0.1, bottom_frac=0.2, svm_c=0.5)
        self.assertGreater(float(res["directions"][0][3]), 0.9)
        self.assertEqual(str(res["method"]), "svm")
        self.assertAlmostEqual(float(res["bottom_frac"]), 0.2, places=5)

    def test_fit_rejects_unknown_method(self) -> None:
        with self.assertRaises(ValueError):
            fit_directions(".", method="nope")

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