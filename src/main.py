"""
FastAPI Application Entry Point

Responsibility:
- Initialize FastAPI application
- Configure startup/shutdown events
- Include API routes
- Provide production-ready configuration

Design Decisions:
- Load FAISS index and models at startup (not per-request)
- Simple, minimal configuration
- CORS enabled for development/testing
- Auto-generated OpenAPI documentation
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup/shutdown events.
    
    WHY startup initialization:
    - FAISS index loading is expensive (~seconds)
    - Embedding model loading is expensive (~seconds, ~100MB)
    - Load once at startup, not per-request
    - Improves first-request latency
    
    WHY this pattern:
    - FastAPI recommended approach (lifespan pattern)
    - Clean separation of concerns
    - Explicit resource management
    """
    # Startup
    logger.info("=" * 60)
    logger.info("SHL ASSESSMENT RECOMMENDATION API - STARTING")
    logger.info("=" * 60)
    
    try:
        # Import retriever to trigger lazy loading
        from src.retrieval.retriever import Retriever
        
        logger.info("Initializing retriever service...")
        retriever = Retriever()
        
        # Trigger index loading by calling get_index_stats
        # This forces lazy loading to happen now (not on first request)
        stats = retriever.get_index_stats()
        
        logger.info(f"✓ FAISS index loaded: {stats['total_items']} assessments")
        logger.info(f"✓ Index type: {stats['index_type']}")
        logger.info(f"✓ Vector dimension: {stats['dimension']}")
        logger.info(f"✓ Embedding model: {stats['model']}")
        
        logger.info("=" * 60)
        logger.info("API READY - Accepting requests")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        logger.error("API may not function correctly")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")


# Initialize FastAPI application
app = FastAPI(
    title="SHL Assessment Recommendation API",
    description="Semantic search and recommendation engine for SHL assessments using FAISS and sentence transformers",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add CORS middleware
# WHY CORS:
# - Allows frontend applications to call API
# - Development/testing from different origins
# - Production: configure allowed origins more strictly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, tags=["Recommendations"])

logger.info("FastAPI application configured")


# Optional: Run directly with uvicorn
if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting Uvicorn server...")
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set to True for development
        log_level="info"
    )
