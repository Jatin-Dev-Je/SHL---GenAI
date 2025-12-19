"""
API module - FastAPI endpoints and request/response schemas.
"""

from .schemas import (
    RecommendationRequest,
    RecommendationItem,
    RecommendationResponse,
    HealthResponse
)
from .routes import router

__all__ = [
    'RecommendationRequest',
    'RecommendationItem',
    'RecommendationResponse',
    'HealthResponse',
    'router'
]
