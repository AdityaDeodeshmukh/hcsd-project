"""Featurizer contract. Does not download CLIP weights."""

import inspect
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcsd_project.featurizers.base import Featurizer, l2_normalize

try:
    from hcsd_project.featurizers.clip import ClipFeaturizer
except ModuleNotFoundError:
    ClipFeaturizer = None


class _Fixed(Featurizer):
    def __init__(self, image_features: torch.Tensor, text_features: torch.Tensor) -> None:
        self._image_features = image_features
        self._text_features = text_features

    def encode_images(self, images):
        if len(images) != self._image_features.shape[0]:
            raise AssertionError("unexpected image count")
        return self._image_features

    def encode_texts(self, texts):
        if len(texts) != self._text_features.shape[0]:
            raise AssertionError("unexpected text count")
        return self._text_features


class FeaturizerTests(unittest.TestCase):
    def test_cosine_normalizes_raw_vectors(self) -> None:
        featurizer = _Fixed(
            torch.tensor([[3.0, 0.0], [0.0, 4.0]]),
            torch.tensor([[0.0, 5.0], [2.0, 0.0]]),
        )
        similarity = featurizer.cosine_similarity([object(), object()], ["up", "right"])
        expected = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        self.assertTrue(torch.allclose(similarity, expected, atol=1e-6))

    def test_cosine_rejects_empty_input(self) -> None:
        featurizer = _Fixed(torch.zeros(1, 2), torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            featurizer.cosine_similarity([], ["a person"])
        with self.assertRaises(ValueError):
            featurizer.cosine_similarity([object()], [])

    def test_l2_normalize_unit_rows(self) -> None:
        normalized = l2_normalize(torch.tensor([[3.0, 4.0], [0.0, -2.0]]))
        norms = normalized.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(2)))

    @unittest.skipUnless(ClipFeaturizer is not None, "open_clip is not installed")
    def test_clip_featurizer_subclasses_base(self) -> None:
        self.assertTrue(issubclass(ClipFeaturizer, Featurizer))
        signature = inspect.signature(ClipFeaturizer.__init__)
        self.assertEqual(signature.parameters["model_name"].default, "ViT-B-32-quickgelu")
        self.assertEqual(signature.parameters["pretrained"].default, "openai")
        self.assertEqual(signature.parameters["score"].default, "cos_diff")


if __name__ == "__main__":
    unittest.main()
