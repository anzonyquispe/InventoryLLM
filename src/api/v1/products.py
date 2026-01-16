"""
Product CRUD API endpoints.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_db_session
from src.models.schemas import (
    Product,
    ProductCreate,
    ProductUpdate,
    ProductList,
    CategoryEnum
)
from src.services.product_service import ProductService

router = APIRouter(prefix="/products", tags=["Products"])


def get_product_service(
    session: AsyncSession = Depends(get_db_session)
) -> ProductService:
    """Dependency for product service."""
    return ProductService(session)


@router.post("/", response_model=Product, status_code=status.HTTP_201_CREATED)
async def create_product(
    data: ProductCreate,
    service: ProductService = Depends(get_product_service)
) -> Product:
    """
    Create a new product.

    Automatically generates and stores the embedding for similarity search.
    """
    # Check if SKU already exists
    existing = await service.get_by_sku(data.sku)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Product with SKU '{data.sku}' already exists"
        )

    return await service.create(data)


@router.get("/{product_id}", response_model=Product)
async def get_product(
    product_id: int,
    service: ProductService = Depends(get_product_service)
) -> Product:
    """Get a product by ID."""
    product = await service.get_by_id(product_id)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product {product_id} not found"
        )
    return product


@router.get("/sku/{sku}", response_model=Product)
async def get_product_by_sku(
    sku: str,
    service: ProductService = Depends(get_product_service)
) -> Product:
    """Get a product by SKU."""
    product = await service.get_by_sku(sku)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product with SKU '{sku}' not found"
        )
    return product


@router.get("/", response_model=ProductList)
async def list_products(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: Optional[CategoryEnum] = None,
    service: ProductService = Depends(get_product_service)
) -> ProductList:
    """
    List products with pagination.

    Optionally filter by category.
    """
    products, total = await service.list_products(
        page=page,
        page_size=page_size,
        category=category
    )

    return ProductList(
        items=products,
        total=total,
        page=page,
        page_size=page_size
    )


@router.put("/{product_id}", response_model=Product)
async def update_product(
    product_id: int,
    data: ProductUpdate,
    service: ProductService = Depends(get_product_service)
) -> Product:
    """
    Update a product.

    If name, description, or category changes, the embedding
    will be automatically regenerated.
    """
    # Check if trying to update SKU to existing one
    if data.sku:
        existing = await service.get_by_sku(data.sku)
        if existing and existing.id != product_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Product with SKU '{data.sku}' already exists"
            )

    product = await service.update(product_id, data)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product {product_id} not found"
        )
    return product


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_product(
    product_id: int,
    service: ProductService = Depends(get_product_service)
) -> None:
    """Delete a product."""
    deleted = await service.delete(product_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product {product_id} not found"
        )
