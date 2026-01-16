"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime
from enum import IntEnum
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class CategoryEnum(IntEnum):
    """Product categories (stored as single byte in QR)."""
    ELECTRONICS = 1
    CLOTHING = 2
    FOOD = 3
    HOUSEHOLD = 4
    OFFICE = 5
    TOOLS = 6
    AUTOMOTIVE = 7
    HEALTH = 8
    SPORTS = 9
    TOYS = 10
    OTHER = 255


# ============ Product Schemas ============

class ProductBase(BaseModel):
    """Base product fields."""
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    category: CategoryEnum
    sku: str = Field(..., min_length=3, max_length=50)
    price: float = Field(..., gt=0, le=21000000)  # Max ~$21M (fits in int32 cents)
    quantity: int = Field(..., ge=0, le=65535)  # Max uint16
    location: Optional[str] = Field(None, max_length=100)
    supplier: Optional[str] = Field(None, max_length=100)


class ProductCreate(ProductBase):
    """Schema for creating a new product."""
    pass


class ProductUpdate(BaseModel):
    """Schema for updating a product (all fields optional)."""
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    category: Optional[CategoryEnum] = None
    sku: Optional[str] = Field(None, min_length=3, max_length=50)
    price: Optional[float] = Field(None, gt=0, le=21000000)
    quantity: Optional[int] = Field(None, ge=0, le=65535)
    location: Optional[str] = Field(None, max_length=100)
    supplier: Optional[str] = Field(None, max_length=100)


class Product(ProductBase):
    """Full product schema with database fields."""
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ProductList(BaseModel):
    """Paginated list of products."""
    items: list[Product]
    total: int
    page: int
    page_size: int


# ============ QR Code Schemas ============

class QREncodeRequest(BaseModel):
    """Request to encode a product into QR code."""
    product_id: int


class QREncodeResponse(BaseModel):
    """Response with encoded QR code."""
    product_id: int
    qr_image_base64: str
    payload_size_bytes: int
    compression_ratio: float
    qr_version: int


class QRDecodeRequest(BaseModel):
    """Request to decode a QR code."""
    qr_image_base64: str


class QRDecodeResponse(BaseModel):
    """Response with decoded product information."""
    product: Optional[Product] = None
    confidence: float = Field(..., ge=0, le=1)
    exact_match: bool
    embedded_price: float
    embedded_quantity: int
    embedded_category_id: int
    scan_timestamp: datetime
    sku_hash: int


# ============ Search Schemas ============

class SimilaritySearchRequest(BaseModel):
    """Request for similarity search."""
    query_text: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=100)


class SearchResult(BaseModel):
    """Single search result."""
    product: Product
    similarity_score: float = Field(..., ge=-1, le=1)


class SimilaritySearchResponse(BaseModel):
    """Response with similarity search results."""
    results: list[SearchResult]
    query_text: str


class EmbeddingSearchRequest(BaseModel):
    """Request for search by raw embedding."""
    embedding: list[float] = Field(..., min_length=384, max_length=384)
    top_k: int = Field(5, ge=1, le=100)


# ============ Health Check ============

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    embedding_model: str
