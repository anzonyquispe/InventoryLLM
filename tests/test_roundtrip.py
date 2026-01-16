"""
End-to-end roundtrip tests.
"""

import pytest

from src.services.qr_codec import QRCodec
from src.services.compression import CompressionService
from src.services.embedding import EmbeddingService


class TestFullRoundtrip:
    """Test complete encode -> QR -> decode -> identify flow."""

    @pytest.fixture
    def services(self):
        """Create service instances."""
        return {
            "embedding": EmbeddingService(),
            "compression": CompressionService(),
            "qr_codec": QRCodec()
        }

    def test_product_identification_flow(self, services):
        """Test the full product identification workflow."""
        qr_codec = services["qr_codec"]
        compression = services["compression"]

        # Step 1: Create product and generate QR
        product_data = {
            "name": "Premium Wireless Mouse",
            "sku": "MOUSE-WL-PRO",
            "price": 59.99,
            "quantity": 150,
            "category_id": 1,
            "description": "Ergonomic wireless mouse with precision tracking"
        }

        qr_image, encode_result = qr_codec.encode_product(**product_data)

        # Step 2: Decode QR (simulating scan)
        payload = qr_codec.decode_image(qr_image)

        # Step 3: Verify we can recover the data
        assert payload.price_cents == 5999
        assert payload.quantity == 150
        assert payload.category_id == 1

        # Step 4: Verify SKU hash for identification
        expected_hash = compression.compute_sku_hash(product_data["sku"])
        assert payload.sku_hash == expected_hash

        # Step 5: Get embedding for similarity search
        embedding = qr_codec.get_embedding_from_payload(payload)
        assert embedding.shape == (384,)

    def test_multiple_products_distinguishable(self, services):
        """Multiple products should be distinguishable by their embeddings."""
        qr_codec = services["qr_codec"]
        embedding_service = services["embedding"]

        products = [
            {
                "name": "USB-C Charging Cable",
                "sku": "CABLE-USBC-1M",
                "price": 12.99,
                "quantity": 500,
                "category_id": 1,
                "description": "1 meter USB-C fast charging cable"
            },
            {
                "name": "Mechanical Keyboard",
                "sku": "KB-MECH-RGB",
                "price": 89.99,
                "quantity": 75,
                "category_id": 1,
                "description": "RGB mechanical gaming keyboard"
            },
            {
                "name": "Organic Green Tea",
                "sku": "TEA-GREEN-ORG",
                "price": 15.99,
                "quantity": 200,
                "category_id": 3,
                "description": "Premium organic green tea leaves"
            }
        ]

        # Encode all products
        qr_images = []
        for product in products:
            qr_image, _ = qr_codec.encode_product(**product)
            qr_images.append(qr_image)

        # Decode and get embeddings
        embeddings = []
        for qr_image in qr_images:
            payload = qr_codec.decode_image(qr_image)
            embeddings.append(qr_codec.get_embedding_from_payload(payload))

        # Calculate all pairwise similarities
        # Similar category products (cable vs keyboard - both electronics)
        sim_01 = embedding_service.cosine_similarity(embeddings[0], embeddings[1])
        # Different category (keyboard vs tea)
        sim_12 = embedding_service.cosine_similarity(embeddings[1], embeddings[2])
        # Different category (cable vs tea)
        sim_02 = embedding_service.cosine_similarity(embeddings[0], embeddings[2])

        # Electronics should be more similar to each other than to food
        assert sim_01 > sim_12 or sim_01 > sim_02, \
            "Same-category products should have higher similarity"

    def test_qr_size_acceptable(self, services):
        """QR codes should fit within size limits."""
        qr_codec = services["qr_codec"]

        # Test with a product with maximum description length
        long_description = "A " * 400 + "product"  # ~800 chars

        _, result = qr_codec.encode_product(
            name="Product with Long Description",
            sku="LONG-DESC-PROD",
            price=99.99,
            quantity=10,
            category_id=5,
            description=long_description
        )

        # Payload should still be under 500 bytes after compression
        assert result.payload_size < 500
        # QR version should be reasonable (under version 25)
        assert result.qr_version < 25

    def test_price_precision_preserved(self, services):
        """Prices should be preserved with cent precision."""
        qr_codec = services["qr_codec"]

        test_prices = [0.01, 0.99, 1.00, 9.99, 99.99, 999.99, 9999.99]

        for price in test_prices:
            qr_image, _ = qr_codec.encode_product(
                name="Price Test Product",
                sku=f"PRICE-{int(price*100)}",
                price=price,
                quantity=1,
                category_id=1
            )

            payload = qr_codec.decode_image(qr_image)
            recovered_price = payload.price_cents / 100

            assert recovered_price == price, f"Price {price} not preserved"
