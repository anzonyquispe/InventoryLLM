"""
API v1 router aggregation.
"""

from fastapi import APIRouter

from src.api.v1.products import router as products_router
from src.api.v1.qr import router as qr_router
from src.api.v1.search import router as search_router

# Create main v1 router
router = APIRouter(prefix="/api/v1")

# Include sub-routers
router.include_router(products_router)
router.include_router(qr_router)
router.include_router(search_router)
