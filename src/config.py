from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    """Application configuration."""

    # Application
    app_name: str = "Inventory QR System"
    debug: bool = False

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/products.db"

    # Embedding Model
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Compression
    compression_level: int = 9

    # QR Code
    qr_box_size: int = 10
    qr_border: int = 4

    # Search
    similarity_threshold: float = 0.7
    default_search_k: int = 5

    # Paths
    data_dir: Path = Path("./data")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
