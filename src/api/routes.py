"""
FastAPI Routes

Responsibility:
- Define HTTP endpoints
- Accept validated requests (Pydantic schemas)
- Call business logic modules (query_builder, retriever, recommender)
- Return validated responses
- No ML or FAISS logic here (thin controller pattern)

Design Rationale:
- Separation of concerns (HTTP layer vs business logic)
- Easy to test (business logic is independent)
- Clear error messages for API consumers
- Minimal logging (just request/response tracking)
"""

import logging
from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any

from src.api.schemas import (
    RecommendationRequest,
    RecommendationResponse,
    RecommendationItem,
    HealthResponse
)
from src.retrieval.query_builder import QueryBuilder
from src.retrieval.retriever import Retriever
from src.retrieval.recommender import Recommender

# Setup logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter()

# Initialize services once (will be loaded lazily on first use)
# WHY global instances:
# - FAISS index and model are expensive to load
# - Lazy loading = fast startup, loaded on first request
# - Shared across requests = efficient memory usage
_retriever = Retriever()
_recommender = Recommender()


@router.post(
    "/recommend",
    response_model=RecommendationResponse,
    summary="Get Assessment Recommendations",
    description="Recommend SHL assessments based on job role, skills, and preferences using semantic search"
)
async def recommend_assessments(request: RecommendationRequest) -> RecommendationResponse:
    """
    Recommend SHL assessments based on user requirements.
    
    WHY this endpoint design:
    - POST method (request body allows complex queries)
    - Async for scalability (though current logic is sync)
    - Pydantic validation automatic (type safety)
    - Clear error messages for debugging
    
    Process:
    1. Validate request has meaningful input
    2. Build semantic query text
    3. Perform FAISS retrieval
    4. Apply filtering and boosting
    5. Format and return results
    
    Args:
        request: RecommendationRequest with user criteria
    
    Returns:
        RecommendationResponse with ranked recommendations
    
    Raises:
        HTTPException: 400 if invalid input, 500 if processing error
    """
    logger.info(f"Received recommendation request: job_role={request.job_role}, top_k={request.top_k}")
    
    try:
        # Step 1: Validate request has at least one search criterion
        if not request.has_meaningful_input():
            logger.warning("Request rejected: no meaningful input provided")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one search criterion required (job_role, job_level, skills, or assessment_type)"
            )
        
        # Step 2: Build semantic query text
        # Convert structured input → natural language text for embedding
        user_input = {
            'job_role': request.job_role,
            'job_level': request.job_level,
            'skills': request.skills,
            'assessment_type': request.assessment_type
        }
        
        query_text = QueryBuilder.build_query_text(user_input)
        logger.info(f"Built query text: '{query_text[:100]}...'")
        
        # Step 3: Perform FAISS retrieval
        # Retriever handles: embedding query, searching FAISS, mapping results
        retrieval_results = _retriever.search(query_text, top_k=request.top_k)
        logger.info(f"Retrieved {len(retrieval_results)} results from FAISS")
        
        # Step 4: Apply recommendation logic
        # Recommender handles: filtering, boosting, re-ranking
        user_filters = {
            'job_level': request.job_level,
            'assessment_type': request.assessment_type
        }
        
        final_recommendations = _recommender.recommend(
            retrieval_results,
            user_filters=user_filters,
            apply_boosting=True
        )
        logger.info(f"After filtering/boosting: {len(final_recommendations)} recommendations")
        
        # Step 5: Format response
        # Convert internal format → API schema
        recommendation_items = [
            RecommendationItem(
                assessment_id=item['assessment_id'],
                assessment_name=item['assessment_name'],
                assessment_type=item['assessment_type'],
                job_level=item['job_level'],
                skills=item['skills'],
                duration_minutes=item['duration_minutes'],
                similarity_score=item['similarity_score'],
                description=item['description']
            )
            for item in final_recommendations
        ]
        
        response = RecommendationResponse(
            query=query_text,
            total_results=len(recommendation_items),
            recommendations=recommendation_items
        )
        
        logger.info(f"Returning {response.total_results} recommendations")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions (already formatted)
        raise
    
    except Exception as e:
        # Catch any unexpected errors
        logger.error(f"Error processing recommendation request: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check if the recommendation service is operational and FAISS index is loaded"
)
async def health_check() -> HealthResponse:
    """
    Check service health and index status.
    
    WHY health endpoint:
    - Allows monitoring systems to verify service is up
    - Checks that FAISS index is accessible
    - Provides basic diagnostics
    
    Returns:
        HealthResponse with status and index info
    """
    try:
        # Check if retriever can access index
        stats = _retriever.get_index_stats()
        
        return HealthResponse(
            status="healthy",
            index_loaded=stats['total_items'] > 0,
            total_assessments=stats['total_items']
        )
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            index_loaded=False,
            total_assessments=0
        )


@router.get(
    "/",
    summary="API Root",
    description="Welcome endpoint with API information"
)
async def root() -> Dict[str, str]:
    """
    API root endpoint.
    
    Returns:
        Basic API information
    """
    return {
        "message": "SHL Assessment Recommendation API",
        "version": "1.0.0",
        "endpoints": {
            "recommend": "POST /recommend - Get assessment recommendations",
            "health": "GET /health - Health check",
            "docs": "GET /docs - Interactive API documentation"
        }
    }
