"""
Product service with business logic.

Handles CRUD operations and coordinates embedding generation.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import ProductModel
from src.models.schemas import (
    ProductCreate,
    ProductUpdate,
    Product,
    CategoryEnum
)
from src.services.embedding import EmbeddingService, get_embedding_service
from src.services.vector_db import VectorDBService, VectorSearchResult


@dataclass
class ProductMatch:
    """Result of finding a product by embedding."""
    product: Product
    similarity_score: float
    sku_matched: bool


class ProductService:
    """
    Service for product operations.

    Coordinates database operations with embedding generation
    and vector indexing.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: EmbeddingService | None = None
    ):
        """
        Initialize product service.

        Args:
            session: SQLAlchemy async session
            embedding_service: Optional embedding service instance
        """
        self.session = session
        self.embedding = embedding_service or get_embedding_service()
        self.vector_db = VectorDBService(session)

    def _model_to_schema(self, model: ProductModel) -> Product:
        """Convert database model to Pydantic schema."""
        return Product(
            id=model.id,
            name=model.name,
            description=model.description,
            category=CategoryEnum(model.category),
            sku=model.sku,
            price=model.price,
            quantity=model.quantity,
            location=model.location,
            supplier=model.supplier,
            created_at=model.created_at,
            updated_at=model.updated_at
        )

    async def create(self, data: ProductCreate) -> Product:
        """
        Create a new product with embedding.

        Args:
            data: Product creation data

        Returns:
            Created product
        """
        # Generate embedding
        text = self.embedding.generate_product_text(
            name=data.name,
            description=data.description,
            category=data.category.name
        )
        embedding = self.embedding.encode(text)

        # Create database model
        product = ProductModel(
            name=data.name,
            description=data.description,
            category=data.category.value,
            sku=data.sku,
            price=data.price,
            quantity=data.quantity,
            location=data.location,
            supplier=data.supplier,
            embedding=embedding.astype(np.float32).tobytes()
        )

        self.session.add(product)
        await self.session.flush()
        await self.session.refresh(product)

        return self._model_to_schema(product)

    async def get_by_id(self, product_id: int) -> Optional[Product]:
        """
        Get product by ID.

        Args:
            product_id: Product ID

        Returns:
            Product if found, None otherwise
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if product:
            return self._model_to_schema(product)
        return None

    async def get_by_sku(self, sku: str) -> Optional[Product]:
        """
        Get product by SKU.

        Args:
            sku: Product SKU

        Returns:
            Product if found, None otherwise
        """
        stmt = select(ProductModel).where(ProductModel.sku == sku)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if product:
            return self._model_to_schema(product)
        return None

    async def list_products(
        self,
        page: int = 1,
        page_size: int = 20,
        category: Optional[CategoryEnum] = None
    ) -> tuple[list[Product], int]:
        """
        List products with pagination.

        Args:
            page: Page number (1-indexed)
            page_size: Items per page
            category: Optional category filter

        Returns:
            Tuple of (products list, total count)
        """
        # Build base query
        base_query = select(ProductModel)
        count_query = select(func.count(ProductModel.id))

        if category:
            base_query = base_query.where(ProductModel.category == category.value)
            count_query = count_query.where(ProductModel.category == category.value)

        # Get total count
        count_result = await self.session.execute(count_query)
        total = count_result.scalar()

        # Get paginated results
        offset = (page - 1) * page_size
        stmt = base_query.offset(offset).limit(page_size).order_by(ProductModel.id)
        result = await self.session.execute(stmt)
        products = result.scalars().all()

        return [self._model_to_schema(p) for p in products], total

    async def update(
        self,
        product_id: int,
        data: ProductUpdate
    ) -> Optional[Product]:
        """
        Update a product.

        Args:
            product_id: Product ID
            data: Update data

        Returns:
            Updated product if found, None otherwise
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if not product:
            return None

        # Update fields
        update_data = data.model_dump(exclude_unset=True)
        needs_reembedding = False

        for field, value in update_data.items():
            if field == "category":
                setattr(product, field, value.value)
            else:
                setattr(product, field, value)

            # Check if we need to regenerate embedding
            if field in ("name", "description", "category"):
                needs_reembedding = True

        # Regenerate embedding if semantic fields changed
        if needs_reembedding:
            text = self.embedding.generate_product_text(
                name=product.name,
                description=product.description,
                category=CategoryEnum(product.category).name
            )
            embedding = self.embedding.encode(text)
            product.embedding = embedding.astype(np.float32).tobytes()

        product.updated_at = datetime.utcnow()
        await self.session.flush()

        return self._model_to_schema(product)

    async def delete(self, product_id: int) -> bool:
        """
        Delete a product.

        Args:
            product_id: Product ID

        Returns:
            True if deleted, False if not found
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if not product:
            return False

        await self.session.delete(product)
        await self.session.flush()
        return True

    async def search_similar(
        self,
        query_text: str,
        top_k: int = 5
    ) -> list[tuple[Product, float]]:
        """
        Search for products similar to query text.

        Args:
            query_text: Search query
            top_k: Number of results

        Returns:
            List of (product, similarity_score) tuples
        """
        # Generate query embedding
        embedding = self.embedding.encode(query_text)

        # Search vector DB
        results = await self.vector_db.search(embedding, k=top_k)

        # Fetch full products
        products = []
        for result in results:
            product = await self.get_by_id(result.product_id)
            if product:
                products.append((product, result.similarity_score))

        return products

    async def find_by_embedding(
        self,
        embedding: np.ndarray,
        sku_hash: int
    ) -> ProductMatch:
        """
        Find product by embedding and SKU hash.

        First tries to match by SKU hash, then falls back to
        similarity search.

        Args:
            embedding: Query embedding
            sku_hash: SKU hash for verification

        Returns:
            ProductMatch with found product and metadata
        """
        # Try to find by SKU hash first
        exact_result = await self.vector_db.find_by_sku_hash(sku_hash, embedding)

        if exact_result:
            product = await self.get_by_id(exact_result.product_id)
            if product:
                return ProductMatch(
                    product=product,
                    similarity_score=exact_result.similarity_score,
                    sku_matched=True
                )

        # Fall back to similarity search
        results = await self.vector_db.search(embedding, k=1)

        if results:
            product = await self.get_by_id(results[0].product_id)
            if product:
                return ProductMatch(
                    product=product,
                    similarity_score=results[0].similarity_score,
                    sku_matched=False
                )

        # No match found - return empty match
        return ProductMatch(
            product=None,
            similarity_score=0.0,
            sku_matched=False
        )

    async def get_embedding(self, product_id: int) -> Optional[np.ndarray]:
        """
        Get embedding for a product.

        Args:
            product_id: Product ID

        Returns:
            Embedding vector if found, None otherwise
        """
        stmt = select(ProductModel).where(ProductModel.id == product_id)
        result = await self.session.execute(stmt)
        product = result.scalar_one_or_none()

        if product and product.embedding:
            return np.frombuffer(product.embedding, dtype=np.float32)
        return None
