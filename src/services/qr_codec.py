"""
QR Code codec for encoding/decoding product embeddings.

Generates QR codes containing compressed vector embeddings
and decodes them back to product information.
"""

import io
import time
from dataclasses import dataclass

import numpy as np
import qrcode
from qrcode.constants import ERROR_CORRECT_L
from PIL import Image
from pyzbar.pyzbar import decode as pyzbar_decode

from src.services.compression import (
    CompressionService,
    CompressionStats,
    QRPayload
)
from src.services.embedding import EmbeddingService


@dataclass
class EncodeResult:
    """Result of QR encoding operation."""
    image_bytes: bytes
    payload_size: int
    compression_ratio: float
    qr_version: int


class QRCodec:
    """
    Encode and decode QR codes with embedded product vectors.

    The QR code contains:
    - Quantized semantic embedding (384 bytes)
    - Structured product data (SKU, price, quantity, etc.)
    - All compressed with zlib (~250-350 bytes final)
    """

    # QR code capacity limits (binary mode, L error correction)
    MAX_PAYLOAD_SIZE = 2953  # QR v40 max

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        compression_service: CompressionService | None = None,
        box_size: int = 10,
        border: int = 4
    ):
        """
        Initialize QR codec.

        Args:
            embedding_service: Service for generating embeddings
            compression_service: Service for compression
            box_size: Size of each QR module in pixels
            border: Border size in modules
        """
        self.embedding = embedding_service or EmbeddingService()
        self.compression = compression_service or CompressionService()
        self.box_size = box_size
        self.border = border

    def _create_qr_image(self, data: bytes) -> tuple[bytes, int]:
        """
        Generate QR code image from binary data.

        Args:
            data: Binary payload to encode

        Returns:
            tuple of (PNG image bytes, QR version used)
        """
        qr = qrcode.QRCode(
            version=None,  # Auto-size based on data
            error_correction=ERROR_CORRECT_L,  # 7% error correction, max capacity
            box_size=self.box_size,
            border=self.border,
        )

        # Add binary data
        qr.add_data(data)
        qr.make(fit=True)

        # Create image
        img = qr.make_image(fill_color="black", back_color="white")

        # Convert to PNG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")

        return buffer.getvalue(), qr.version

    def encode_product(
        self,
        name: str,
        sku: str,
        price: float,
        quantity: int,
        category_id: int,
        description: str | None = None,
        category_name: str | None = None,
        timestamp: int | None = None
    ) -> tuple[bytes, EncodeResult]:
        """
        Encode product information into a QR code.

        Args:
            name: Product name
            sku: Product SKU
            price: Product price
            quantity: Current quantity
            category_id: Category identifier (0-255)
            description: Optional product description
            category_name: Optional category name for embedding
            timestamp: Optional timestamp (defaults to current time)

        Returns:
            tuple of (QR image bytes, encoding result)

        Raises:
            ValueError: If payload exceeds QR capacity
        """
        # Generate text for embedding
        text = self.embedding.generate_product_text(
            name=name,
            description=description,
            category=category_name
        )

        # Generate embedding
        embedding = self.embedding.encode(text)

        # Use current timestamp if not provided
        if timestamp is None:
            timestamp = int(time.time())

        # Pack payload
        compressed, stats = self.compression.pack_payload(
            embedding=embedding,
            sku=sku,
            price=price,
            quantity=quantity,
            category_id=category_id,
            timestamp=timestamp
        )

        # Check size
        if len(compressed) > self.MAX_PAYLOAD_SIZE:
            raise ValueError(
                f"Compressed payload ({len(compressed)} bytes) exceeds "
                f"QR capacity ({self.MAX_PAYLOAD_SIZE} bytes)"
            )

        # Generate QR code
        qr_image, qr_version = self._create_qr_image(compressed)

        result = EncodeResult(
            image_bytes=qr_image,
            payload_size=stats.compressed_size,
            compression_ratio=stats.compression_ratio,
            qr_version=qr_version
        )

        return qr_image, result

    def decode_image(self, image_bytes: bytes) -> QRPayload:
        """
        Decode QR code image to payload.

        Args:
            image_bytes: PNG/JPEG image bytes

        Returns:
            Decoded QRPayload

        Raises:
            ValueError: If no QR code found or decoding fails
        """
        # Load image
        image = Image.open(io.BytesIO(image_bytes))

        # Decode QR
        decoded = pyzbar_decode(image)

        if not decoded:
            raise ValueError("No QR code found in image")

        # Get binary data from first QR code
        qr_data = decoded[0].data

        # Unpack payload
        return self.compression.unpack_payload(qr_data)

    def decode_binary(self, raw_data: bytes) -> QRPayload:
        """
        Decode raw binary QR data to payload.

        Args:
            raw_data: Raw binary data from QR scan

        Returns:
            Decoded QRPayload
        """
        return self.compression.unpack_payload(raw_data)

    def get_embedding_from_payload(self, payload: QRPayload) -> np.ndarray:
        """
        Extract dequantized embedding from payload.

        Args:
            payload: Decoded QR payload

        Returns:
            384-dimensional float32 embedding
        """
        return payload.embedding


# Singleton instance
_qr_codec: QRCodec | None = None


def get_qr_codec() -> QRCodec:
    """Get or create singleton QR codec."""
    global _qr_codec
    if _qr_codec is None:
        _qr_codec = QRCodec()
    return _qr_codec
