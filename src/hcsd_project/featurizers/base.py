"""Shared interface for image-text featurizers.

CLIP is the first implementation. A later model such as SigLIP can subclass
the same base without changing callers.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch


def l2_normalize(features: torch.Tensor) -> torch.Tensor:
    """Return row-wise L2-normalized features."""
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class Featurizer(ABC):
    """Image and text embeddings compared by cosine similarity."""

    @abstractmethod
    def encode_images(self, images) -> torch.Tensor:
        """Embed a batch of images. Returns shape ``[n_images, dim]``, L2-normalized."""

    @abstractmethod
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Embed texts. Returns shape ``[n_texts, dim]``, L2-normalized."""

    def cosine_similarity(self, images, texts: Sequence[str]) -> torch.Tensor:
        """Cosine similarity, shape ``[n_images, n_texts]``.

        Rows follow ``images`` and columns follow ``texts``. Embeddings are
        normalized here as well, so a subclass that returns raw vectors still
        produces a cosine.
        """
        if len(images) == 0:
            raise ValueError("cosine_similarity requires at least one image")
        if len(texts) == 0:
            raise ValueError("cosine_similarity requires at least one text")
        image_features = l2_normalize(self.encode_images(images))
        text_features = l2_normalize(self.encode_texts(texts))
        return image_features @ text_features.T
