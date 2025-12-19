"""
Response models for API endpoints.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class ProductRecommendation(BaseModel):
    """Individual SHL product recommendation."""
    
    product_id: str = Field(..., description="Unique product identifier")
    product_name: str = Field(..., description="SHL product name")
    description: str = Field(..., description="Product description")
    category: Optional[str] = Field(None, description="Product category")
    target_audience: Optional[str] = Field(None, description="Target audience")
    similarity_score: float = Field(
        ..., 
        description="Similarity score (0-1, higher is better)",
        ge=0.0,
        le=1.0
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "product_id": "TLCP",
                "product_name": "Team Leadership Competency Profile",
                "description": "Assessment of leadership competencies for team leaders",
                "category": "Leadership",
                "target_audience": "Managers",
                "similarity_score": 0.92
            }
        }


class RecommendationResponse(BaseModel):
    """Response schema for recommendation endpoint."""
    
    query: str = Field(..., description="Original user query")
    recommendations: List[ProductRecommendation] = Field(
        ..., 
        description="List of recommended SHL products"
    )
    count: int = Field(..., description="Number of recommendations returned")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "leadership assessment tools",
                "recommendations": [
                    {
                        "product_id": "TLCP",
                        "product_name": "Team Leadership Competency Profile",
                        "description": "Assessment of leadership competencies",
                        "category": "Leadership",
                        "target_audience": "Managers",
                        "similarity_score": 0.92
                    }
                ],
                "count": 1
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    index_size: Optional[int] = Field(None, description="Number of products in index")
