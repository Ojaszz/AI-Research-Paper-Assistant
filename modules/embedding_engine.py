"""Generate embeddings using Sentence Transformers."""

import numpy as np
from typing import List, Optional

from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    """Wraps a Sentence Transformers model to produce embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors so IndexFlatL2 distance ~= cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of strings into L2-normalized vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        embeddings = self._normalize(embeddings)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string as an L2-normalized vector."""
        if not text:
            return []
        embedding = self.model.encode([text], convert_to_numpy=True)
        embedding = self._normalize(embedding)
        return embedding[0].tolist()
