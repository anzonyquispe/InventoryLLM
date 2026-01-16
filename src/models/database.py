"""
SQLAlchemy database models and connection management.
"""

from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    LargeBinary,
    create_engine,
    event
)
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine
)
from sqlalchemy.orm import declarative_base

from src.config import get_settings

Base = declarative_base()


class ProductModel(Base):
    """SQLAlchemy model for products."""

    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    description = Column(String(1000), nullable=True)
    category = Column(Integer, nullable=False)  # CategoryEnum value
    sku = Column(String(50), nullable=False, unique=True, index=True)
    price = Column(Float, nullable=False)
    quantity = Column(Integer, nullable=False, default=0)
    location = Column(String(100), nullable=True)
    supplier = Column(String(100), nullable=True)

    # Embedding stored as binary blob
    embedding = Column(LargeBinary, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<Product(id={self.id}, name='{self.name}', sku='{self.sku}')>"


# Async engine and session factory
_async_engine = None
_async_session_factory = None


def get_async_engine():
    """Get or create async database engine."""
    global _async_engine
    if _async_engine is None:
        settings = get_settings()
        _async_engine = create_async_engine(
            settings.database_url,
            echo=settings.debug
        )
    return _async_engine


def get_async_session_factory():
    """Get or create async session factory."""
    global _async_session_factory
    if _async_session_factory is None:
        engine = get_async_engine()
        _async_session_factory = async_sessionmaker(
            engine,
            class_=AsyncSession,
            expire_on_commit=False
        )
    return _async_session_factory


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database sessions."""
    session_factory = get_async_session_factory()
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db():
    """Initialize database tables."""
    engine = get_async_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Close database connections."""
    global _async_engine
    if _async_engine:
        await _async_engine.dispose()
        _async_engine = None
