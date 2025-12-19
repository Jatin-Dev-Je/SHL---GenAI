"""
API endpoint for product recommendations.
HTTP layer only - business logic in services.
"""
from fastapi import APIRouter, HTTPException, status
from app.models.request import RecommendationRequest
from app.models.response import RecommendationResponse, ProductRecommendation
from app.services.recommender import Recommender
from app.core.logging import logger

router = APIRouter(prefix="/api", tags=["recommendations"])

# Initialize recommender service (singleton pattern)
_recommender: Recommender = None


def get_recommender() -> Recommender:
    """Get or create recommender instance."""
    global _recommender
    if _recommender is None:
        logger.info("Initializing recommender service")
        _recommender = Recommender()
    return _recommender


@router.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get SHL product recommendations based on job requirements or query.
    
    Args:
        request: Recommendation request with query and top_k
        
    Returns:
        Recommendation response with product suggestions and similarity scores
    """
    try:
        logger.info(f"Received recommendation request: {request.query[:100]}")
        
        # Get recommender service
        recommender = get_recommender()
        
        # Get recommendations
        recommendations = recommender.recommend(
            query=request.query,
            top_k=request.top_k
        )
        
        # Convert to response model
        product_recommendations = [
            ProductRecommendation(**rec) for rec in recommendations
        ]
        
        response = RecommendationResponse(
            query=request.query,
            recommendations=product_recommendations,
            count=len(product_recommendations)
        )
        
        logger.info(f"Returning {response.count} recommendations")
        return response
        
    except Exception as e:
        logger.error(f"Error processing recommendation request: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating recommendations: {str(e)}"
        )


@router.post("/rebuild-index")
async def rebuild_index():
    """
    Rebuild the FAISS index from catalog data.
    Use this after updating the product catalog.
    
    Returns:
        Success message with index statistics
    """
    try:
        logger.info("Rebuilding FAISS index")
        recommender = get_recommender()
        recommender.build_index()
        
        stats = recommender.get_index_stats()
        
        return {
            "status": "success",
            "message": "FAISS index rebuilt successfully",
            "stats": stats
        }
        
    except Exception as e:
        logger.error(f"Error rebuilding index: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error rebuilding index: {str(e)}"
        )


@router.get("/index-stats")
async def get_index_stats():
    """
    Get statistics about the current FAISS index.
    
    Returns:
        Index statistics
    """
    try:
        recommender = get_recommender()
        stats = recommender.get_index_stats()
        
        return {
            "status": "success",
            "stats": stats
        }
        
    except Exception as e:
        logger.error(f"Error getting index stats: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting index stats: {str(e)}"
        )
