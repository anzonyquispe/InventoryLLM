"""
QR Code encoding/decoding API endpoints.
"""

import base64
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_db_session
from src.models.schemas import (
    QREncodeRequest,
    QREncodeResponse,
    QRDecodeRequest,
    QRDecodeResponse,
    CategoryEnum
)
from src.services.product_service import ProductService
from src.services.qr_codec import QRCodec, get_qr_codec

router = APIRouter(prefix="/qr", tags=["QR Codes"])


def get_product_service(
    session: AsyncSession = Depends(get_db_session)
) -> ProductService:
    """Dependency for product service."""
    return ProductService(session)


@router.post("/encode", response_model=QREncodeResponse)
async def encode_product_to_qr(
    request: QREncodeRequest,
    service: ProductService = Depends(get_product_service),
    qr_codec: QRCodec = Depends(get_qr_codec)
) -> QREncodeResponse:
    """
    Generate a QR code containing compressed embedding for a product.

    The QR code contains:
    - Quantized semantic embedding (for similarity search)
    - Structured data (SKU hash, price, quantity, category)
    - All compressed with zlib (~250-350 bytes)
    """
    product = await service.get_by_id(request.product_id)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product {request.product_id} not found"
        )

    # Encode to QR
    qr_image, result = qr_codec.encode_product(
        name=product.name,
        sku=product.sku,
        price=product.price,
        quantity=product.quantity,
        category_id=product.category.value,
        description=product.description,
        category_name=product.category.name
    )

    return QREncodeResponse(
        product_id=product.id,
        qr_image_base64=base64.b64encode(qr_image).decode("utf-8"),
        payload_size_bytes=result.payload_size,
        compression_ratio=result.compression_ratio,
        qr_version=result.qr_version
    )


@router.get("/encode/{product_id}/image", response_class=Response)
async def get_qr_image(
    product_id: int,
    service: ProductService = Depends(get_product_service),
    qr_codec: QRCodec = Depends(get_qr_codec)
) -> Response:
    """
    Get QR code as PNG image.

    Returns the QR code directly as an image file.
    """
    product = await service.get_by_id(product_id)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product {product_id} not found"
        )

    qr_image, _ = qr_codec.encode_product(
        name=product.name,
        sku=product.sku,
        price=product.price,
        quantity=product.quantity,
        category_id=product.category.value,
        description=product.description,
        category_name=product.category.name
    )

    return Response(
        content=qr_image,
        media_type="image/png",
        headers={
            "Content-Disposition": f"inline; filename=product_{product_id}_qr.png"
        }
    )


@router.post("/decode", response_model=QRDecodeResponse)
async def decode_qr_to_product(
    request: QRDecodeRequest,
    service: ProductService = Depends(get_product_service),
    qr_codec: QRCodec = Depends(get_qr_codec)
) -> QRDecodeResponse:
    """
    Decode a QR code and retrieve product information.

    Process:
    1. Parse binary payload from QR
    2. Dequantize embedding
    3. Search database for matching product
    4. Return product with embedded real-time data (price, quantity)
    """
    try:
        # Decode base64 image
        image_bytes = base64.b64decode(request.qr_image_base64)

        # Decode QR code
        payload = qr_codec.decode_image(image_bytes)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode QR code: {str(e)}"
        )

    # Get embedding from payload
    embedding = qr_codec.get_embedding_from_payload(payload)

    # Find matching product
    match = await service.find_by_embedding(embedding, payload.sku_hash)

    return QRDecodeResponse(
        product=match.product,
        confidence=match.similarity_score,
        exact_match=match.sku_matched,
        embedded_price=payload.price_cents / 100,
        embedded_quantity=payload.quantity,
        embedded_category_id=payload.category_id,
        scan_timestamp=datetime.fromtimestamp(payload.timestamp),
        sku_hash=payload.sku_hash
    )


@router.post("/decode/raw")
async def decode_raw_qr_data(
    raw_data: bytes,
    service: ProductService = Depends(get_product_service),
    qr_codec: QRCodec = Depends(get_qr_codec)
) -> QRDecodeResponse:
    """
    Decode raw binary QR data (for direct scanner integration).

    Accepts the raw bytes from a QR scanner without image decoding.
    """
    try:
        payload = qr_codec.decode_binary(raw_data)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    embedding = qr_codec.get_embedding_from_payload(payload)
    match = await service.find_by_embedding(embedding, payload.sku_hash)

    return QRDecodeResponse(
        product=match.product,
        confidence=match.similarity_score,
        exact_match=match.sku_matched,
        embedded_price=payload.price_cents / 100,
        embedded_quantity=payload.quantity,
        embedded_category_id=payload.category_id,
        scan_timestamp=datetime.fromtimestamp(payload.timestamp),
        sku_hash=payload.sku_hash
    )
