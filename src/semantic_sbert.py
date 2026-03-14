from __future__ import annotations

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from .text_utils import clean_text


class SBERTEncoder:
    """
    Encodes text into dense embeddings using SentenceTransformers.
    Normalizes embeddings so cosine similarity = dot product.
    """

    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        cleaned = [clean_text(t) for t in texts]
        emb = self.model.encode(
            cleaned,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # important
        )
        return emb.astype(np.float32)