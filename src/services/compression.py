"""
Compression service for vector quantization and binary packing.

This module handles:
- Quantizing float32 vectors to uint8 (lossy compression)
- Packing vectors and structured data into binary format
- Compressing with zlib for QR code storage
"""

import struct
import zlib
import hashlib
import numpy as np
from dataclasses import dataclass


@dataclass
class CompressionStats:
    """Statistics about compression operation."""
    raw_size: int
    compressed_size: int
    compression_ratio: float


@dataclass
class QRPayload:
    """Decoded payload from QR code."""
    version: int
    min_val: float
    scale: float
    quantized_vector: bytes
    sku_hash: int
    price_cents: int
    quantity: int
    category_id: int
    timestamp: int
    checksum: int

    @property
    def embedding(self) -> np.ndarray:
        """Get dequantized embedding vector."""
        return CompressionService.dequantize(
            self.quantized_vector,
            self.min_val,
            self.scale
        )


class CompressionService:
    """
    Handle vector quantization and binary packing for QR codes.

    Binary Format (411 bytes raw):
    - Version: 1 byte
    - Min value: 4 bytes (float32)
    - Scale: 4 bytes (float32)
    - Reserved: 4 bytes
    - Vector: 384 bytes (uint8)
    - SKU hash: 4 bytes (uint32)
    - Price: 4 bytes (int32, cents)
    - Quantity: 2 bytes (uint16)
    - Category ID: 1 byte (uint8)
    - Timestamp: 4 bytes (uint32)
    - Checksum: 2 bytes (uint16)
    """

    VERSION = 1
    VECTOR_DIM = 384

    # Binary format strings
    HEADER_FORMAT = "<BffI"  # version(1), min(4), scale(4), reserved(4) = 13 bytes
    STRUCT_FORMAT = "<IiHBI"  # sku_hash(4), price(4), qty(2), cat(1), ts(4) = 15 bytes

    @staticmethod
    def quantize(vector: np.ndarray) -> tuple[bytes, float, float]:
        """
        Quantize float32 vector to uint8.

        Maps the vector's value range to 0-255, reducing precision
        but maintaining relative relationships between values.

        Args:
            vector: 384-dimensional float32 array

        Returns:
            tuple of (quantized_bytes, min_val, scale)
        """
        if vector.shape != (CompressionService.VECTOR_DIM,):
            raise ValueError(
                f"Expected {CompressionService.VECTOR_DIM} dimensions, "
                f"got {vector.shape}"
            )

        min_val = float(vector.min())
        max_val = float(vector.max())

        # Handle edge case where all values are the same
        if max_val == min_val:
            scale = 1.0
            quantized = np.full(
                CompressionService.VECTOR_DIM,
                127,
                dtype=np.uint8
            )
        else:
            scale = (max_val - min_val) / 255.0
            quantized = np.round((vector - min_val) / scale).astype(np.uint8)

        return quantized.tobytes(), min_val, scale

    @staticmethod
    def dequantize(data: bytes, min_val: float, scale: float) -> np.ndarray:
        """
        Dequantize uint8 back to float32.

        Reconstructs approximate float values from quantized representation.

        Args:
            data: 384 bytes of quantized values
            min_val: Minimum value used during quantization
            scale: Scale factor used during quantization

        Returns:
            384-dimensional float32 array
        """
        quantized = np.frombuffer(data, dtype=np.uint8)
        return quantized.astype(np.float32) * scale + min_val

    @staticmethod
    def compute_sku_hash(sku: str) -> int:
        """
        Compute 32-bit hash of SKU for verification.

        Args:
            sku: Product SKU string

        Returns:
            32-bit unsigned integer hash
        """
        return int(hashlib.md5(sku.encode()).hexdigest()[:8], 16)

    @staticmethod
    def compute_checksum(data: bytes) -> int:
        """
        Compute CRC16 checksum for data integrity.

        Args:
            data: Binary data to checksum

        Returns:
            16-bit checksum value
        """
        return zlib.crc32(data) & 0xFFFF

    def pack_payload(
        self,
        embedding: np.ndarray,
        sku: str,
        price: float,
        quantity: int,
        category_id: int,
        timestamp: int
    ) -> tuple[bytes, CompressionStats]:
        """
        Pack all data into compressed binary format.

        Args:
            embedding: 384-dim float32 embedding vector
            sku: Product SKU
            price: Product price (will be stored as cents)
            quantity: Product quantity
            category_id: Category identifier (0-255)
            timestamp: Unix timestamp

        Returns:
            tuple of (compressed_bytes, compression_stats)
        """
        # Validate inputs
        if quantity < 0 or quantity > 65535:
            raise ValueError("Quantity must be 0-65535")
        if category_id < 0 or category_id > 255:
            raise ValueError("Category ID must be 0-255")

        # Quantize embedding
        quant_vector, min_val, scale = self.quantize(embedding)

        # Pack header (13 bytes)
        header = struct.pack(
            self.HEADER_FORMAT,
            self.VERSION,
            min_val,
            scale,
            0  # reserved
        )

        # Compute structured data values
        sku_hash = self.compute_sku_hash(sku)
        price_cents = int(price * 100)

        # Pack structured data without checksum (15 bytes)
        struct_data = struct.pack(
            self.STRUCT_FORMAT,
            sku_hash,
            price_cents,
            quantity,
            category_id,
            timestamp
        )

        # Combine: header (13) + vector (384) + struct (15) = 412 bytes
        raw_payload = header + quant_vector + struct_data

        # Compute and append checksum
        checksum = self.compute_checksum(raw_payload)
        final_payload = raw_payload + struct.pack("<H", checksum)

        # Total raw: 414 bytes
        raw_size = len(final_payload)

        # Compress with zlib
        compressed = zlib.compress(final_payload, level=9)

        stats = CompressionStats(
            raw_size=raw_size,
            compressed_size=len(compressed),
            compression_ratio=len(compressed) / raw_size
        )

        return compressed, stats

    def unpack_payload(self, compressed: bytes) -> QRPayload:
        """
        Unpack compressed binary payload.

        Args:
            compressed: zlib-compressed binary data

        Returns:
            QRPayload dataclass with all decoded fields

        Raises:
            ValueError: If checksum validation fails
            zlib.error: If decompression fails
        """
        # Decompress
        raw = zlib.decompress(compressed)

        # Verify checksum (last 2 bytes)
        stored_checksum = struct.unpack("<H", raw[-2:])[0]
        computed_checksum = self.compute_checksum(raw[:-2])

        if stored_checksum != computed_checksum:
            raise ValueError(
                f"Checksum mismatch: stored={stored_checksum}, "
                f"computed={computed_checksum}"
            )

        # Parse header
        header_size = struct.calcsize(self.HEADER_FORMAT)
        version, min_val, scale, _ = struct.unpack(
            self.HEADER_FORMAT,
            raw[:header_size]
        )

        # Check version compatibility
        if version != self.VERSION:
            raise ValueError(
                f"Unsupported payload version: {version}, "
                f"expected {self.VERSION}"
            )

        # Extract quantized vector
        vector_start = header_size
        vector_end = vector_start + self.VECTOR_DIM
        quant_vector = raw[vector_start:vector_end]

        # Parse structured data
        struct_start = vector_end
        struct_size = struct.calcsize(self.STRUCT_FORMAT)
        sku_hash, price_cents, quantity, category_id, timestamp = struct.unpack(
            self.STRUCT_FORMAT,
            raw[struct_start:struct_start + struct_size]
        )

        return QRPayload(
            version=version,
            min_val=min_val,
            scale=scale,
            quantized_vector=quant_vector,
            sku_hash=sku_hash,
            price_cents=price_cents,
            quantity=quantity,
            category_id=category_id,
            timestamp=timestamp,
            checksum=stored_checksum
        )
