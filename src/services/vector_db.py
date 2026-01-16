"""
Vector database service for similarity search.

Uses brute-force cosine similarity search over embeddings
stored in SQLite. For larger datasets, consider using
FAISS or sqlite-vec extension.
"""

from dataclasses import dataclass
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import ProductModel


@dataclass
class VectorSearchResult:
    """Result from vector similarity search."""
    product_id: int
    sku: str
    similarity_score: float


class VectorDBService:
    """
    Vector similarity search service.

    Implements brute-force cosine similarity search.
    Embeddings are stored as binary blobs in the products table.
    """

    EMBEDDING_DIM = 384

    def __init__(self, session: AsyncSession):
        """
        Initialize vector DB service.

        Args:
            session: SQLAlchemy async session
        """
        self.session = session

    def _embedding_to_bytes(self, embedding: np.ndarray) -> bytes:
        """Convert numpy array to binary blob."""
        return embedding.astype(np.float32).tobytes()

    def _bytes_to_embedding(self, data: bytes) -> np.ndarray:
        """Convert binary blob to numpy array."""
        return np.frombuffer(data, dtype=np.float32)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.

        Args:
            a: First vector
            b: Second vector

        Returns:
            Cosine similarity score (-1 to 1)
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(np.dot(a, b) / (norm_a * norm_b))

    async def index_product(
        self,
        product_id: int,
        embedding: np.ndarray
    ) -> None:
        """
        Store embedding for a product.

        Args:
            product_id: Product ID
            embedding: 384-dim embedding vector
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if product:
            product.embedding = self._embedding_to_bytes(embedding)
            await self.session.flush()

    async def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        threshold: float = 0.0
    ) -> list[VectorSearchResult]:
        """
        Find k nearest neighbors to query embedding.

        Args:
            query_embedding: Query vector (384 dimensions)
            k: Number of results to return
            threshold: Minimum similarity score

        Returns:
            List of search results sorted by similarity (descending)
        """
        # Get all products with embeddings
        stmt = select(ProductModel).where(ProductModel.embedding.isnot(None))
        result = await self.session.execute(stmt)
        products = result.scalars().all()

        if not products:
            return []

        # Compute similarities
        results = []
        for product in products:
            embedding = self._bytes_to_embedding(product.embedding)
            similarity = self._cosine_similarity(query_embedding, embedding)

            if similarity >= threshold:
                results.append(VectorSearchResult(
                    product_id=product.id,
                    sku=product.sku,
                    similarity_score=similarity
                ))

        # Sort by similarity descending and take top k
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:k]

    async def find_by_sku_hash(
        self,
        sku_hash: int,
        query_embedding: np.ndarray
    ) -> VectorSearchResult | None:
        """
        Find product by SKU hash and verify with embedding similarity.

        Args:
            sku_hash: 32-bit SKU hash
            query_embedding: Embedding to verify against

        Returns:
            Search result if found and similar, None otherwise
        """
        from src.services.compression import CompressionService

        # Get all products and check hash
        stmt = select(ProductModel).where(ProductModel.embedding.isnot(None))
        result = await self.session.execute(stmt)
        products = result.scalars().all()

        for product in products:
            computed_hash = CompressionService.compute_sku_hash(product.sku)
            if computed_hash == sku_hash:
                # Found matching SKU hash, verify with embedding
                if product.embedding:
                    embedding = self._bytes_to_embedding(product.embedding)
                    similarity = self._cosine_similarity(query_embedding, embedding)

                    return VectorSearchResult(
                        product_id=product.id,
                        sku=product.sku,
                        similarity_score=similarity
                    )

        return None

    async def delete_product(self, product_id: int) -> None:
        """
        Remove embedding for a product.

        Args:
            product_id: Product ID
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if product:
            product.embedding = None
            await self.session.flush()
