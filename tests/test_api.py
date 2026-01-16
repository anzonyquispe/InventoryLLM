"""
API endpoint tests.
"""

import base64
import pytest


class TestHealthEndpoint:
    """Test health check endpoint."""

    @pytest.mark.asyncio
    async def test_health_check(self, client):
        """Health endpoint should return healthy status."""
        response = await client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "embedding_model" in data


class TestProductsAPI:
    """Test product CRUD endpoints."""

    @pytest.mark.asyncio
    async def test_create_product(self, client):
        """Should create a new product."""
        product_data = {
            "name": "Test Headphones",
            "description": "Wireless Bluetooth headphones",
            "category": 1,
            "sku": "HP-TEST-001",
            "price": 79.99,
            "quantity": 100,
            "location": "Warehouse A",
            "supplier": "AudioTech Inc"
        }

        response = await client.post("/api/v1/products/", json=product_data)

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == product_data["name"]
        assert data["sku"] == product_data["sku"]
        assert data["price"] == product_data["price"]
        assert "id" in data
        assert "created_at" in data

    @pytest.mark.asyncio
    async def test_create_duplicate_sku_fails(self, client):
        """Should reject duplicate SKU."""
        product_data = {
            "name": "Product 1",
            "category": 1,
            "sku": "DUPLICATE-SKU",
            "price": 10.00,
            "quantity": 10
        }

        # Create first product
        response = await client.post("/api/v1/products/", json=product_data)
        assert response.status_code == 201

        # Try to create duplicate
        response = await client.post("/api/v1/products/", json=product_data)
        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_get_product(self, client):
        """Should retrieve a product by ID."""
        # Create product
        product_data = {
            "name": "Get Test Product",
            "category": 2,
            "sku": "GET-TEST-001",
            "price": 25.00,
            "quantity": 50
        }
        create_response = await client.post("/api/v1/products/", json=product_data)
        product_id = create_response.json()["id"]

        # Get product
        response = await client.get(f"/api/v1/products/{product_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == product_id
        assert data["name"] == product_data["name"]

    @pytest.mark.asyncio
    async def test_get_nonexistent_product(self, client):
        """Should return 404 for nonexistent product."""
        response = await client.get("/api/v1/products/99999")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_list_products(self, client):
        """Should list products with pagination."""
        # Create some products
        for i in range(5):
            await client.post("/api/v1/products/", json={
                "name": f"List Test Product {i}",
                "category": 1,
                "sku": f"LIST-TEST-{i:03d}",
                "price": 10.00 + i,
                "quantity": 10
            })

        # List products
        response = await client.get("/api/v1/products/?page=1&page_size=3")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 3
        assert data["total"] == 5
        assert data["page"] == 1
        assert data["page_size"] == 3

    @pytest.mark.asyncio
    async def test_update_product(self, client):
        """Should update a product."""
        # Create product
        create_response = await client.post("/api/v1/products/", json={
            "name": "Update Test",
            "category": 1,
            "sku": "UPDATE-TEST",
            "price": 10.00,
            "quantity": 10
        })
        product_id = create_response.json()["id"]

        # Update product
        response = await client.put(
            f"/api/v1/products/{product_id}",
            json={"price": 15.00, "quantity": 20}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["price"] == 15.00
        assert data["quantity"] == 20

    @pytest.mark.asyncio
    async def test_delete_product(self, client):
        """Should delete a product."""
        # Create product
        create_response = await client.post("/api/v1/products/", json={
            "name": "Delete Test",
            "category": 1,
            "sku": "DELETE-TEST",
            "price": 10.00,
            "quantity": 10
        })
        product_id = create_response.json()["id"]

        # Delete product
        response = await client.delete(f"/api/v1/products/{product_id}")
        assert response.status_code == 204

        # Verify deleted
        response = await client.get(f"/api/v1/products/{product_id}")
        assert response.status_code == 404


class TestQRAPI:
    """Test QR code endpoints."""

    @pytest.mark.asyncio
    async def test_encode_qr(self, client):
        """Should generate QR code for product."""
        # Create product
        create_response = await client.post("/api/v1/products/", json={
            "name": "QR Test Product",
            "category": 1,
            "sku": "QR-TEST-001",
            "price": 49.99,
            "quantity": 100
        })
        product_id = create_response.json()["id"]

        # Generate QR
        response = await client.post(
            "/api/v1/qr/encode",
            json={"product_id": product_id}
        )

        assert response.status_code == 200
        data = response.json()
        assert "qr_image_base64" in data
        assert data["payload_size_bytes"] > 0
        assert data["payload_size_bytes"] < 500

    @pytest.mark.asyncio
    async def test_encode_decode_roundtrip(self, client):
        """Should be able to decode what was encoded."""
        # Create product
        create_response = await client.post("/api/v1/products/", json={
            "name": "Roundtrip Test Headphones",
            "description": "Premium audio device",
            "category": 1,
            "sku": "RT-TEST-001",
            "price": 79.99,
            "quantity": 50
        })
        product_id = create_response.json()["id"]

        # Generate QR
        encode_response = await client.post(
            "/api/v1/qr/encode",
            json={"product_id": product_id}
        )
        qr_base64 = encode_response.json()["qr_image_base64"]

        # Decode QR
        decode_response = await client.post(
            "/api/v1/qr/decode",
            json={"qr_image_base64": qr_base64}
        )

        assert decode_response.status_code == 200
        data = decode_response.json()
        assert data["embedded_price"] == 79.99
        assert data["embedded_quantity"] == 50
        assert data["exact_match"] == True
        assert data["product"]["id"] == product_id

    @pytest.mark.asyncio
    async def test_get_qr_image(self, client):
        """Should return QR code as PNG image."""
        # Create product
        create_response = await client.post("/api/v1/products/", json={
            "name": "Image Test",
            "category": 1,
            "sku": "IMG-TEST",
            "price": 10.00,
            "quantity": 10
        })
        product_id = create_response.json()["id"]

        # Get QR image
        response = await client.get(f"/api/v1/qr/encode/{product_id}/image")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"


class TestSearchAPI:
    """Test similarity search endpoints."""

    @pytest.mark.asyncio
    async def test_similarity_search(self, client):
        """Should find similar products."""
        # Create some products
        products = [
            {
                "name": "Wireless Bluetooth Earbuds",
                "description": "True wireless audio",
                "category": 1,
                "sku": "SEARCH-EAR",
                "price": 49.99,
                "quantity": 100
            },
            {
                "name": "Bluetooth Headphones Over-Ear",
                "description": "Premium wireless audio",
                "category": 1,
                "sku": "SEARCH-HP",
                "price": 79.99,
                "quantity": 50
            },
            {
                "name": "Kitchen Blender",
                "description": "High-speed food processor",
                "category": 4,
                "sku": "SEARCH-BLEND",
                "price": 39.99,
                "quantity": 30
            }
        ]

        for product in products:
            await client.post("/api/v1/products/", json=product)

        # Search for audio products
        response = await client.post(
            "/api/v1/search/similar",
            json={"query_text": "wireless audio headphones", "top_k": 3}
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) > 0

        # First result should be audio-related
        top_result = data["results"][0]
        assert "audio" in top_result["product"]["name"].lower() or \
               "headphones" in top_result["product"]["name"].lower() or \
               "earbuds" in top_result["product"]["name"].lower()
