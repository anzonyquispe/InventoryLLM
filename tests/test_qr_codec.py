"""
Tests for QR code encoding and decoding.
"""

import pytest
from PIL import Image
import io

from src.services.qr_codec import QRCodec
from src.services.compression import CompressionService
from src.services.embedding import EmbeddingService


@pytest.fixture
def qr_codec():
    """Create QR codec instance."""
    return QRCodec()


class TestQREncoding:
    """Test QR code generation."""

    def test_encode_product_creates_image(self, qr_codec):
        """Encoding should produce a valid PNG image."""
        qr_image, result = qr_codec.encode_product(
            name="Test Product",
            sku="TEST-001",
            price=29.99,
            quantity=100,
            category_id=1,
            description="A test product for unit testing"
        )

        # Check it's a valid PNG
        img = Image.open(io.BytesIO(qr_image))
        assert img.format == "PNG"
        assert img.size[0] > 0
        assert img.size[1] > 0

    def test_encode_returns_stats(self, qr_codec):
        """Encoding should return compression statistics."""
        _, result = qr_codec.encode_product(
            name="Test Product",
            sku="TEST-002",
            price=49.99,
            quantity=50,
            category_id=2
        )

        assert result.payload_size > 0
        assert result.payload_size < 500  # Should be under 500 bytes
        assert result.compression_ratio < 1.0
        assert result.qr_version >= 1

    def test_encode_different_products_different_qr(self, qr_codec):
        """Different products should create different QR codes."""
        qr1, _ = qr_codec.encode_product(
            name="Product A",
            sku="SKU-A",
            price=10.00,
            quantity=10,
            category_id=1
        )

        qr2, _ = qr_codec.encode_product(
            name="Product B",
            sku="SKU-B",
            price=20.00,
            quantity=20,
            category_id=2
        )

        # Images should be different
        assert qr1 != qr2


class TestQRDecoding:
    """Test QR code decoding."""

    def test_encode_decode_roundtrip(self, qr_codec):
        """Encoding then decoding should preserve data."""
        original_data = {
            "name": "Wireless Headphones",
            "sku": "WH-PRO-100",
            "price": 79.99,
            "quantity": 250,
            "category_id": 1,
            "description": "Premium wireless headphones with noise cancellation"
        }

        # Encode
        qr_image, _ = qr_codec.encode_product(**original_data)

        # Decode
        payload = qr_codec.decode_image(qr_image)

        # Verify structured data
        assert payload.price_cents == 7999
        assert payload.quantity == 250
        assert payload.category_id == 1

        # Verify SKU hash matches
        expected_hash = CompressionService.compute_sku_hash(original_data["sku"])
        assert payload.sku_hash == expected_hash

    def test_decode_extracts_embedding(self, qr_codec):
        """Decoding should extract a valid embedding."""
        qr_image, _ = qr_codec.encode_product(
            name="Test Product",
            sku="TEST-EMB",
            price=19.99,
            quantity=5,
            category_id=3
        )

        payload = qr_codec.decode_image(qr_image)
        embedding = qr_codec.get_embedding_from_payload(payload)

        # Check embedding shape
        assert embedding.shape == (384,)
        # Check it's not all zeros
        assert not (embedding == 0).all()

    def test_decode_invalid_image_raises(self, qr_codec):
        """Decoding invalid data should raise an error."""
        # Create a blank image (no QR code)
        img = Image.new("RGB", (100, 100), color="white")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")

        with pytest.raises(ValueError, match="No QR code found"):
            qr_codec.decode_image(buffer.getvalue())


class TestEmbeddingSimilarityAfterQR:
    """Test that embeddings maintain similarity after QR encoding."""

    def test_similar_products_similar_embeddings(self, qr_codec):
        """Similar products should have similar embeddings after QR roundtrip."""
        # Create two similar products
        qr1, _ = qr_codec.encode_product(
            name="Bluetooth Wireless Earbuds",
            sku="BT-EARBUDS-1",
            price=49.99,
            quantity=100,
            category_id=1,
            description="True wireless earbuds with premium sound"
        )

        qr2, _ = qr_codec.encode_product(
            name="Wireless Bluetooth Headphones",
            sku="BT-HP-1",
            price=79.99,
            quantity=50,
            category_id=1,
            description="Over-ear wireless headphones with noise cancellation"
        )

        # Create a dissimilar product
        qr3, _ = qr_codec.encode_product(
            name="Kitchen Blender",
            sku="BLENDER-1",
            price=39.99,
            quantity=30,
            category_id=4,
            description="High-speed blender for smoothies"
        )

        # Decode and get embeddings
        emb1 = qr_codec.get_embedding_from_payload(qr_codec.decode_image(qr1))
        emb2 = qr_codec.get_embedding_from_payload(qr_codec.decode_image(qr2))
        emb3 = qr_codec.get_embedding_from_payload(qr_codec.decode_image(qr3))

        # Calculate similarities
        embedding_service = EmbeddingService()
        sim_12 = embedding_service.cosine_similarity(emb1, emb2)
        sim_13 = embedding_service.cosine_similarity(emb1, emb3)

        # Similar products should have higher similarity
        assert sim_12 > sim_13, "Audio products should be more similar to each other than to kitchen appliances"
