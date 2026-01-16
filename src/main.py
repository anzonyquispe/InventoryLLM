"""
FastAPI application entry point.

Inventory QR System - Store product information as compressed
vector embeddings in QR codes.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_settings
from src.models.database import init_db, close_db
from src.models.schemas import HealthResponse
from src.api.v1.router import router as api_v1_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    settings = get_settings()

    # Ensure data directory exists
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Initialize database
    await init_db()

    yield

    # Cleanup
    await close_db()


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="""
        Inventory Management System with QR-encoded vector embeddings.

        ## Features

        - **Product CRUD**: Create, read, update, delete products
        - **QR Encoding**: Generate QR codes with compressed embeddings
        - **QR Decoding**: Decode QR codes and identify products
        - **Similarity Search**: Find products by semantic similarity

        ## How It Works

        1. Products are stored with semantic embeddings (384 dimensions)
        2. Embeddings are quantized (float32 → uint8) for compression
        3. QR codes contain: quantized embedding + structured data
        4. Decoding uses similarity search to identify products
        """,
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc"
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include API router
    app.include_router(api_v1_router)

    # Health check endpoint
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        """Check application health."""
        return HealthResponse(
            status="healthy",
            version="0.1.0",
            embedding_model=settings.embedding_model
        )

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
