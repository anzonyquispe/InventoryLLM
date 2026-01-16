"""
Tests for the compression service.
"""

import numpy as np
import pytest

from src.services.compression import CompressionService


class TestQuantization:
    """Test vector quantization."""

    def test_quantize_roundtrip(self, compression_service):
        """Quantization should preserve values within tolerance."""
        original = np.random.randn(384).astype(np.float32)

        quant_bytes, min_val, scale = compression_service.quantize(original)
        reconstructed = compression_service.dequantize(quant_bytes, min_val, scale)

        # Check shape preserved
        assert reconstructed.shape == original.shape

        # Check values within quantization error
        max_error = scale  # Maximum error is one quantization step
        assert np.allclose(original, reconstructed, atol=max_error * 1.1)

    def test_quantize_output_size(self, compression_service):
        """Quantized vector should be exactly 384 bytes."""
        vector = np.random.randn(384).astype(np.float32)
        quant_bytes, _, _ = compression_service.quantize(vector)

        assert len(quant_bytes) == 384

    def test_quantize_uniform_vector(self, compression_service):
        """Handle edge case of uniform vector."""
        uniform = np.ones(384, dtype=np.float32) * 0.5

        quant_bytes, min_val, scale = compression_service.quantize(uniform)
        reconstructed = compression_service.dequantize(quant_bytes, min_val, scale)

        # All values should be close to original
        assert np.allclose(reconstructed, uniform, atol=0.01)

    def test_quantize_preserves_order(self, compression_service):
        """Quantization should preserve relative ordering."""
        # Create vector with known ordering
        original = np.array([0.1, 0.5, 0.3, 0.9, 0.2] * 76 + [0.1, 0.5, 0.3, 0.9],
                           dtype=np.float32)

        quant_bytes, min_val, scale = compression_service.quantize(original)
        reconstructed = compression_service.dequantize(quant_bytes, min_val, scale)

        # Check that argmax and argmin are preserved
        assert np.argmax(reconstructed) == np.argmax(original)
        assert np.argmin(reconstructed) == np.argmin(original)


class TestPayloadPacking:
    """Test binary payload packing/unpacking."""

    def test_pack_unpack_roundtrip(self, compression_service):
        """Full pack/unpack should preserve all fields."""
        embedding = np.random.randn(384).astype(np.float32)

        compressed, stats = compression_service.pack_payload(
            embedding=embedding,
            sku="TEST-SKU-123",
            price=99.99,
            quantity=100,
            category_id=1,
            timestamp=1704067200
        )

        payload = compression_service.unpack_payload(compressed)

        # Check structured fields
        assert payload.price_cents == 9999
        assert payload.quantity == 100
        assert payload.category_id == 1
        assert payload.timestamp == 1704067200
        assert payload.version == 1

        # Check embedding can be reconstructed
        reconstructed = payload.embedding
        assert reconstructed.shape == (384,)

    def test_compression_ratio(self, compression_service):
        """Compression should reduce size significantly."""
        embedding = np.random.randn(384).astype(np.float32)

        compressed, stats = compression_service.pack_payload(
            embedding=embedding,
            sku="TEST-SKU",
            price=49.99,
            quantity=50,
            category_id=5,
            timestamp=1704067200
        )

        # Should compress to less than 400 bytes
        assert stats.compressed_size < 400
        # Compression ratio should be reasonable
        assert stats.compression_ratio < 0.9

    def test_checksum_validation(self, compression_service):
        """Corrupted data should fail checksum."""
        embedding = np.random.randn(384).astype(np.float32)

        compressed, _ = compression_service.pack_payload(
            embedding=embedding,
            sku="TEST",
            price=10.00,
            quantity=1,
            category_id=1,
            timestamp=1704067200
        )

        # Corrupt the data
        corrupted = bytearray(compressed)
        corrupted[10] ^= 0xFF  # Flip some bits
        corrupted = bytes(corrupted)

        with pytest.raises(Exception):  # Could be zlib error or checksum error
            compression_service.unpack_payload(corrupted)

    def test_sku_hash_consistency(self, compression_service):
        """Same SKU should always produce same hash."""
        sku = "PRODUCT-ABC-123"

        hash1 = compression_service.compute_sku_hash(sku)
        hash2 = compression_service.compute_sku_hash(sku)

        assert hash1 == hash2

    def test_different_sku_different_hash(self, compression_service):
        """Different SKUs should have different hashes."""
        hash1 = compression_service.compute_sku_hash("SKU-001")
        hash2 = compression_service.compute_sku_hash("SKU-002")

        assert hash1 != hash2

    def test_max_values(self, compression_service):
        """Test with maximum allowed values."""
        embedding = np.random.randn(384).astype(np.float32)

        compressed, _ = compression_service.pack_payload(
            embedding=embedding,
            sku="MAX-TEST",
            price=21000000.00,  # Max price
            quantity=65535,     # Max uint16
            category_id=255,    # Max uint8
            timestamp=2147483647  # Max int32 timestamp
        )

        payload = compression_service.unpack_payload(compressed)

        assert payload.price_cents == 2100000000
        assert payload.quantity == 65535
        assert payload.category_id == 255


class TestEmbeddingSimilarity:
    """Test that quantization preserves semantic similarity."""

    def test_similar_vectors_remain_similar(self, compression_service, embedding_service):
        """Similar embeddings should remain similar after quantization."""
        # Generate embeddings for similar texts
        text1 = "Wireless Bluetooth Headphones Premium Audio"
        text2 = "Bluetooth Wireless Earphones High Quality Sound"
        text3 = "Kitchen Blender Food Processor Appliance"

        emb1 = embedding_service.encode(text1)
        emb2 = embedding_service.encode(text2)
        emb3 = embedding_service.encode(text3)

        # Quantize and dequantize
        def roundtrip(emb):
            q, min_v, scale = compression_service.quantize(emb)
            return compression_service.dequantize(q, min_v, scale)

        emb1_rt = roundtrip(emb1)
        emb2_rt = roundtrip(emb2)
        emb3_rt = roundtrip(emb3)

        # Compute similarities
        sim_12 = embedding_service.cosine_similarity(emb1_rt, emb2_rt)
        sim_13 = embedding_service.cosine_similarity(emb1_rt, emb3_rt)

        # Similar texts should have higher similarity than dissimilar
        assert sim_12 > sim_13, "Related texts should be more similar"
        # Both should be positive
        assert sim_12 > 0.5, "Similar texts should have high similarity"
