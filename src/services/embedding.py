"""
Embedding service using Sentence Transformers.

Generates 384-dimensional semantic embeddings for product text
using the all-MiniLM-L6-v2 model.
"""

import numpy as np
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Generate semantic embeddings for product text.

    Uses the all-MiniLM-L6-v2 model which produces 384-dimensional
    embeddings optimized for semantic similarity tasks.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding service.

        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model_name = model_name
        self._model: "SentenceTransformer | None" = None
        self.dimension = 384

    @property
    def model(self) -> "SentenceTransformer":
        """Lazy load the model on first access."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def generate_product_text(
        self,
        name: str,
        description: str | None = None,
        category: str | None = None
    ) -> str:
        """
        Combine product fields into semantic text for embedding.

        Args:
            name: Product name
            description: Optional product description
            category: Optional category name

        Returns:
            Combined text string optimized for embedding
        """
        parts = [name]

        if description:
            parts.append(description)

        if category:
            parts.append(category.lower().replace("_", " "))

        return " ".join(parts)

    def encode(self, text: str) -> np.ndarray:
        """
        Generate embedding for text.

        Args:
            text: Input text to encode

        Returns:
            384-dimensional float32 numpy array
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        return embedding.astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """
        Batch encoding for efficiency.

        Args:
            texts: List of texts to encode

        Returns:
            numpy array of shape (n, 384)
        """
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings.astype(np.float32)

    def cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Since embeddings are normalized, this is just the dot product.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Similarity score between -1 and 1
        """
        return float(np.dot(embedding1, embedding2))


# Singleton instance
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """Get or create singleton embedding service."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
