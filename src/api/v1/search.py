"""
Similarity search API endpoints.
"""

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_db_session
from src.models.schemas import (
    SimilaritySearchRequest,
    SimilaritySearchResponse,
    EmbeddingSearchRequest,
    SearchResult
)
from src.services.product_service import ProductService

router = APIRouter(prefix="/search", tags=["Search"])


def get_product_service(
    session: AsyncSession = Depends(get_db_session)
) -> ProductService:
    """Dependency for product service."""
    return ProductService(session)


@router.post("/similar", response_model=SimilaritySearchResponse)
async def search_similar_products(
    request: SimilaritySearchRequest,
    service: ProductService = Depends(get_product_service)
) -> SimilaritySearchResponse:
    """
    Search for products similar to a text query.

    Uses semantic similarity based on the query text embedding.
    Returns products ordered by similarity score (highest first).
    """
    results = await service.search_similar(
        query_text=request.query_text,
        top_k=request.top_k
    )

    return SimilaritySearchResponse(
        results=[
            SearchResult(product=product, similarity_score=score)
            for product, score in results
        ],
        query_text=request.query_text
    )


@router.post("/by-embedding", response_model=SimilaritySearchResponse)
async def search_by_embedding(
    request: EmbeddingSearchRequest,
    service: ProductService = Depends(get_product_service)
) -> SimilaritySearchResponse:
    """
    Search for products using a raw embedding vector.

    Useful for finding products similar to a decoded QR embedding
    or for advanced integration scenarios.
    """
    # Convert to numpy array
    embedding = np.array(request.embedding, dtype=np.float32)

    if embedding.shape != (384,):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Embedding must have exactly 384 dimensions, got {embedding.shape[0]}"
        )

    # Search using vector DB directly
    vector_results = await service.vector_db.search(embedding, k=request.top_k)

    # Fetch full products
    results = []
    for vr in vector_results:
        product = await service.get_by_id(vr.product_id)
        if product:
            results.append(SearchResult(
                product=product,
                similarity_score=vr.similarity_score
            ))

    return SimilaritySearchResponse(
        results=results,
        query_text="[embedding search]"
    )
