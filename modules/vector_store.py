"""FAISS vector store for storing and retrieving document chunks."""

import os
import pickle
from typing import List, Optional, Tuple

import faiss
import numpy as np


class VectorStore:
    """FAISS-based vector store with chunk metadata."""

    def __init__(self, dimension: int, index_path: str = "data/index.faiss",
                 meta_path: str = "data/index.pkl"):
        self.dimension = dimension
        self.index_path = index_path
        self.meta_path = meta_path
        self.index: Optional[faiss.Index] = None
        self.chunks: List[dict] = []  # metadata aligned with index vectors

    def _create_index(self) -> faiss.Index:
        return faiss.IndexFlatL2(self.dimension)

    def add(self, embeddings: List[List[float]], chunks: List[dict]) -> None:
        """Add embeddings and their chunk metadata to the store."""
        if not embeddings:
            return
        vectors = np.array(embeddings).astype("float32")
        if self.index is None:
            self.index = self._create_index()
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_embedding: List[float], top_k: int = 5
               ) -> List[dict]:
        """Return the top_k most similar chunks for a query embedding."""
        if self.index is None or not self.chunks:
            return []
        query = np.array([query_embedding]).astype("float32")
        k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(query, k)
        results: List[dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            entry = dict(self.chunks[idx])
            entry["score"] = float(dist)
            results.append(entry)
        return results

    def save(self) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        if self.index is None:
            return
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self) -> bool:
        """Load the FAISS index and chunk metadata from disk.

        Returns True if a store was found and loaded.
        """
        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            return False
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.chunks = pickle.load(f)
        return True

    def clear(self) -> None:
        """Reset the in-memory store."""
        self.index = None
        self.chunks = []

    def count(self) -> int:
        return len(self.chunks)
