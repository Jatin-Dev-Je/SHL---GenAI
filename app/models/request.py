"""
Request models for API endpoints.
"""
from pydantic import BaseModel, Field
from typing import Optional


class RecommendationRequest(BaseModel):
    """Request schema for recommendation endpoint."""
    
    query: str = Field(
        ..., 
        description="User query or job description requiring SHL assessments",
        min_length=1,
        max_length=1000,
        examples=["I need leadership assessment tools for senior managers"]
    )
    top_k: Optional[int] = Field(
        default=5,
        description="Number of recommendations to return",
        ge=1,
        le=20
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "Leadership assessment for managers with team responsibilities",
                "top_k": 5
            }
        }
