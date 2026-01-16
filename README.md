# InventoryLLM

Inventory Management System with QR-encoded vector embeddings.

## Overview

This system uses semantic embeddings (like those used in LLMs) to store product information in QR codes. Instead of plain text, QR codes contain compressed vector embeddings that can be decoded using similarity search.

### Key Innovation

- **Compressed Embeddings in QR**: Product descriptions are converted to 384-dimensional vectors, quantized to uint8, and compressed with zlib
- **Semantic Search**: Products can be identified by similarity even if the exact text isn't stored
- **Hybrid Storage**: QR codes contain both semantic embeddings AND structured data (price, quantity, SKU hash)

### How It Works

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Product    │────▶│  Embedding  │────▶│  Quantize   │────▶│  QR Code    │
│  JSON       │     │  (384-dim)  │     │  + Compress │     │  (~300 B)   │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘

┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  QR Scan    │────▶│  Decompress │────▶│  Similarity │────▶│  Product    │
│             │     │  + Dequant  │     │  Search     │     │  Identified │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
```

## Installation

```bash
# Clone the repository
cd /Users/anzony.quisperojas/Documents/GitHub/InventoryLLM

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For pyzbar on macOS, you may need:
brew install zbar
```

## Quick Start

### Start the Server

```bash
# From the project root
cd /Users/anzony.quisperojas/Documents/GitHub/InventoryLLM
uvicorn src.main:app --reload
```

The API will be available at http://localhost:8000

### API Documentation

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Example Usage

#### 1. Create a Product

```bash
curl -X POST "http://localhost:8000/api/v1/products/" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Wireless Bluetooth Headphones",
    "description": "Premium noise-cancelling headphones",
    "category": 1,
    "sku": "WH-PRO-100",
    "price": 79.99,
    "quantity": 100
  }'
```

#### 2. Generate QR Code

```bash
# Get QR code as base64
curl -X POST "http://localhost:8000/api/v1/qr/encode" \
  -H "Content-Type: application/json" \
  -d '{"product_id": 1}'

# Or download as PNG image
curl -o product_qr.png "http://localhost:8000/api/v1/qr/encode/1/image"
```

#### 3. Decode QR Code

```bash
# Decode from base64 image
curl -X POST "http://localhost:8000/api/v1/qr/decode" \
  -H "Content-Type: application/json" \
  -d '{"qr_image_base64": "<base64_string>"}'
```

#### 4. Search Similar Products

```bash
curl -X POST "http://localhost:8000/api/v1/search/similar" \
  -H "Content-Type: application/json" \
  -d '{"query_text": "wireless audio device", "top_k": 5}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/products/` | Create new product |
| `GET` | `/api/v1/products/{id}` | Get product by ID |
| `GET` | `/api/v1/products/` | List products (paginated) |
| `PUT` | `/api/v1/products/{id}` | Update product |
| `DELETE` | `/api/v1/products/{id}` | Delete product |
| `POST` | `/api/v1/qr/encode` | Generate QR code (base64) |
| `GET` | `/api/v1/qr/encode/{id}/image` | Get QR code as PNG |
| `POST` | `/api/v1/qr/decode` | Decode QR code |
| `POST` | `/api/v1/search/similar` | Similarity search |
| `GET` | `/health` | Health check |

## Technical Details

### QR Code Data Format

The QR code contains compressed binary data (~250-350 bytes):

| Field | Size | Description |
|-------|------|-------------|
| Version | 1 byte | Format version |
| Min Value | 4 bytes | Quantization minimum |
| Scale | 4 bytes | Quantization scale |
| Vector | 384 bytes | Quantized embedding |
| SKU Hash | 4 bytes | MD5 hash of SKU |
| Price | 4 bytes | Price in cents |
| Quantity | 2 bytes | Current quantity |
| Category | 1 byte | Category ID |
| Timestamp | 4 bytes | Unix timestamp |
| Checksum | 2 bytes | CRC16 checksum |

### Embedding Model

Uses `all-MiniLM-L6-v2` from Sentence Transformers:
- 384 dimensions
- Optimized for semantic similarity
- ~80MB model size

### Compression Strategy

1. **Quantization**: float32 (4 bytes) → uint8 (1 byte) per dimension
2. **zlib Compression**: ~40% additional compression
3. **Final size**: ~250-350 bytes (fits in QR Version 15-20)

## Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_compression.py -v

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=html
```

## Project Structure

```
InventoryLLM/
├── src/
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration
│   ├── api/v1/                 # API endpoints
│   │   ├── products.py         # Product CRUD
│   │   ├── qr.py               # QR encode/decode
│   │   └── search.py           # Similarity search
│   ├── models/
│   │   ├── database.py         # SQLAlchemy models
│   │   └── schemas.py          # Pydantic schemas
│   └── services/
│       ├── compression.py      # Vector quantization
│       ├── embedding.py        # Sentence transformers
│       ├── qr_codec.py         # QR generation
│       ├── vector_db.py        # Similarity search
│       └── product_service.py  # Business logic
├── tests/                      # Unit and integration tests
├── data/                       # SQLite database
├── requirements.txt
└── pyproject.toml
```

## Categories

| ID | Category |
|----|----------|
| 1 | Electronics |
| 2 | Clothing |
| 3 | Food |
| 4 | Household |
| 5 | Office |
| 6 | Tools |
| 7 | Automotive |
| 8 | Health |
| 9 | Sports |
| 10 | Toys |
| 255 | Other |

## License

MIT
