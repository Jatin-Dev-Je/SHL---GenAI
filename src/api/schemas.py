"""
API Request and Response Schemas

Responsibility:
- Define explicit data contracts for API endpoints
- Use Pydantic for automatic validation
- Ensure type safety and documentation
- No business logic here

WHY explicit schemas:
- Reviewers can understand API without reading code
- Auto-generated API docs (OpenAPI/Swagger)
- Type safety prevents runtime errors
- Clear contract between frontend and backend
- Validation happens automatically (less error handling needed)
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class RecommendationRequest(BaseModel):
    """
    Request schema for assessment recommendation endpoint.
    
    WHY optional fields:
    - Users may search by any combination of criteria
    - Flexibility improves UX (not all fields required)
    - Validation ensures at least meaningful input provided
    
    Example:
        {
            "job_role": "software engineer",
            "job_level": "entry",
            "skills": ["numerical reasoning", "problem solving"],
            "assessment_type": "cognitive",
            "top_k": 3
        }
    """
    
    job_role: Optional[str] = Field(
        None,
        description="Target job role (e.g., 'software engineer', 'manager')",
        example="software engineer"
    )
    
    job_level: Optional[str] = Field(
        None,
        description="Required job level (e.g., 'entry', 'mid', 'senior')",
        example="entry"
    )
    
    skills: Optional[List[str]] = Field(
        None,
        description="List of required skills",
        example=["numerical reasoning", "problem solving"]
    )
    
    assessment_type: Optional[str] = Field(
        None,
        description="Preferred assessment type (e.g., 'cognitive', 'personality', 'technical')",
        example="cognitive"
    )
    
    top_k: int = Field(
        3,
        ge=1,
        le=10,
        description="Number of recommendations to return (1-10)",
        example=3
    )
    
    @field_validator('job_role', 'job_level', 'assessment_type')
    @classmethod
    def validate_string_fields(cls, v: Optional[str]) -> Optional[str]:
        """
        Validate and normalize string fields.
        
        WHY validation:
        - Lowercase normalization matches catalog data
        - Strip whitespace prevents matching issues
        - Empty strings treated as None for consistency
        """
        if v is not None:
            v = v.strip()
            if not v:  # Empty after strip
                return None
            return v.lower()
        return v
    
    @field_validator('skills')
    @classmethod
    def validate_skills(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """
        Validate and normalize skills list.
        
        WHY validation:
        - Remove empty strings
        - Lowercase normalization
        - Filter duplicates
        """
        if v is not None:
            # Clean and normalize
            cleaned = [s.strip().lower() for s in v if s and s.strip()]
            # Remove duplicates while preserving order
            seen = set()
            unique = []
            for skill in cleaned:
                if skill not in seen:
                    seen.add(skill)
                    unique.append(skill)
            return unique if unique else None
        return v
    
    def has_meaningful_input(self) -> bool:
        """
        Check if request has at least one search criterion.
        
        WHY this check:
        - Prevents empty queries (no meaningful results)
        - Better error message than 500 server error
        - UX improvement
        
        Returns:
            True if at least one field is provided
        """
        return any([
            self.job_role,
            self.job_level,
            self.skills,
            self.assessment_type
        ])


class RecommendationItem(BaseModel):
    """
    Single assessment recommendation with metadata and score.
    
    WHY all these fields:
    - Users need full context to evaluate recommendations
    - Similarity score provides explainability
    - All catalog metadata helps decision-making
    
    Example:
        {
            "assessment_id": "shl-001",
            "assessment_name": "verify cognitive ability",
            "assessment_type": "cognitive",
            "job_level": ["entry", "mid"],
            "skills": ["numerical reasoning", "logical reasoning"],
            "duration_minutes": 36,
            "similarity_score": 0.95,
            "description": "Measures critical reasoning..."
        }
    """
    
    assessment_id: str = Field(
        ...,
        description="Unique assessment identifier",
        example="shl-001"
    )
    
    assessment_name: str = Field(
        ...,
        description="Assessment name",
        example="verify cognitive ability"
    )
    
    assessment_type: str = Field(
        ...,
        description="Assessment type (cognitive, personality, technical)",
        example="cognitive"
    )
    
    job_level: List[str] = Field(
        ...,
        description="Applicable job levels",
        example=["entry", "mid"]
    )
    
    skills: List[str] = Field(
        ...,
        description="Skills assessed by this assessment",
        example=["numerical reasoning", "logical reasoning", "verbal reasoning"]
    )
    
    duration_minutes: int = Field(
        ...,
        description="Assessment duration in minutes",
        example=36
    )
    
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Similarity score (0-1, higher is better match)",
        example=0.95
    )
    
    description: str = Field(
        ...,
        description="Assessment description",
        example="Measures critical reasoning, numerical and verbal problem-solving ability"
    )


class RecommendationResponse(BaseModel):
    """
    Complete response from recommendation endpoint.
    
    WHY this structure:
    - Query echo helps debug/logging
    - Total results shows filtering impact
    - Recommendations list is main payload
    - Clear, self-documenting response
    
    Example:
        {
            "query": "Looking for assessments for: software engineer...",
            "total_results": 2,
            "recommendations": [...]
        }
    """
    
    query: str = Field(
        ...,
        description="Semantic query text that was used for search",
        example="Looking for assessments for: software engineer. Job level: entry..."
    )
    
    total_results: int = Field(
        ...,
        ge=0,
        description="Number of recommendations returned",
        example=2
    )
    
    recommendations: List[RecommendationItem] = Field(
        ...,
        description="List of recommended assessments (ordered by relevance)",
        example=[]
    )


class HealthResponse(BaseModel):
    """
    Health check response.
    
    WHY health endpoint:
    - Allows monitoring systems to check API status
    - Verifies FAISS index is loaded
    - Shows service is operational
    """
    
    status: str = Field(
        ...,
        description="Service status",
        example="healthy"
    )
    
    index_loaded: bool = Field(
        ...,
        description="Whether FAISS index is loaded",
        example=True
    )
    
    total_assessments: int = Field(
        ...,
        ge=0,
        description="Number of assessments in catalog",
        example=3
    )
