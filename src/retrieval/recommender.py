"""
Recommendation Ranker

Responsibility:
- Accept FAISS retrieval results
- Apply simple metadata-based filtering and re-ranking
- Produce final recommendation list
- No ML models, just explainable logic

Design Rationale:
- Post-processing complements semantic search with exact matches
- Simple boosting rules are explainable (critical for reviews)
- Optional filters allow customization without breaking base retrieval
- Transparent scoring helps users understand recommendations
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class Recommender:
    """
    Lightweight recommendation ranker for SHL assessments.
    
    WHY post-processing:
    - Semantic search finds similar items (fuzzy matching)
    - Metadata rules enforce exact constraints (precise matching)
    - Combination = better recommendations than either alone
    
    WHY keep it simple:
    - Complex heuristics are hard to explain to reviewers
    - Simple rules are debuggable and maintainable
    - Transparency > sophistication for this use case
    
    Strategy:
    1. Start with FAISS similarity ranking (base quality)
    2. Apply optional exact-match filters (job_level, type)
    3. Boost scores for exact metadata matches
    4. Re-sort by adjusted scores
    """
    
    def __init__(self):
        """Initialize the recommender."""
        logger.info("Initialized Recommender")
    
    def recommend(
        self,
        retrieval_results: List[Dict[str, Any]],
        user_filters: Optional[Dict[str, Any]] = None,
        apply_boosting: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate final recommendations from retrieval results.
        
        WHY this approach:
        - FAISS gives semantic similarity (already good)
        - Exact metadata matches deserve extra credit (boosting)
        - Hard filters allow users to enforce requirements
        
        Args:
            retrieval_results: Results from FAISS retrieval (with similarity_score)
            user_filters: Optional exact-match filters
                - job_level (str or list): Required job level(s)
                - assessment_type (str): Required assessment type
            apply_boosting: Whether to boost scores for metadata matches
        
        Returns:
            Filtered and re-ranked recommendations
        
        Example:
            Input: [
                {'assessment_name': 'test1', 'similarity_score': 0.9, 'job_level': ['entry']},
                {'assessment_name': 'test2', 'similarity_score': 0.85, 'job_level': ['mid']}
            ]
            Filters: {'job_level': 'entry'}
            Output: [
                {'assessment_name': 'test1', 'similarity_score': 0.9, ...}
            ]
        """
        logger.info(f"Processing {len(retrieval_results)} retrieval results")
        
        # Start with all results
        recommendations = retrieval_results.copy()
        
        # Step 1: Apply hard filters (if provided)
        if user_filters:
            recommendations = self._apply_filters(recommendations, user_filters)
            logger.info(f"After filtering: {len(recommendations)} results")
        
        # Step 2: Apply score boosting (if enabled)
        if apply_boosting and user_filters:
            recommendations = self._apply_boosting(recommendations, user_filters)
            logger.info("Score boosting applied")
        
        # Step 3: Re-sort by adjusted scores
        recommendations = self._sort_by_score(recommendations)
        
        logger.info(f"Returning {len(recommendations)} final recommendations")
        
        return recommendations
    
    def _apply_filters(
        self,
        results: List[Dict[str, Any]],
        filters: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Apply hard filters to remove non-matching assessments.
        
        WHY hard filters:
        - Some requirements are non-negotiable (e.g., job level)
        - Better UX to hide irrelevant items vs showing low scores
        - Reduces noise in final recommendations
        
        Args:
            results: Assessment results
            filters: Filter criteria (job_level, assessment_type)
        
        Returns:
            Filtered results
        """
        filtered = results
        
        # Filter by job_level (if specified)
        job_level_filter = filters.get('job_level')
        if job_level_filter:
            filtered = self._filter_by_job_level(filtered, job_level_filter)
        
        # Filter by assessment_type (if specified)
        type_filter = filters.get('assessment_type')
        if type_filter:
            filtered = self._filter_by_type(filtered, type_filter)
        
        return filtered
    
    def _filter_by_job_level(
        self,
        results: List[Dict[str, Any]],
        required_level: Any
    ) -> List[Dict[str, Any]]:
        """
        Keep only assessments matching required job level.
        
        WHY this logic:
        - Job levels are lists in catalog (e.g., ['entry', 'mid'])
        - Assessment matches if ANY of its levels match user requirement
        - Handles both string and list inputs from user
        
        Args:
            results: Assessment results
            required_level: Required level (str) or levels (list)
        
        Returns:
            Filtered results
        """
        # Normalize required_level to list
        if isinstance(required_level, str):
            required_levels = [required_level.lower()]
        else:
            required_levels = [l.lower() for l in required_level]
        
        filtered = []
        for item in results:
            item_levels = item.get('job_level', [])
            
            # Check if any required level matches any item level
            if any(level in item_levels for level in required_levels):
                filtered.append(item)
        
        logger.info(
            f"Job level filter ({required_levels}): "
            f"{len(results)} -> {len(filtered)} items"
        )
        
        return filtered
    
    def _filter_by_type(
        self,
        results: List[Dict[str, Any]],
        required_type: str
    ) -> List[Dict[str, Any]]:
        """
        Keep only assessments matching required type.
        
        WHY exact match:
        - Assessment types are categorical (cognitive, personality, technical)
        - No partial matching makes sense here
        - Clear, deterministic filtering
        
        Args:
            results: Assessment results
            required_type: Required assessment type
        
        Returns:
            Filtered results
        """
        required_type_lower = required_type.lower()
        
        filtered = [
            item for item in results
            if item.get('assessment_type', '').lower() == required_type_lower
        ]
        
        logger.info(
            f"Assessment type filter ({required_type}): "
            f"{len(results)} -> {len(filtered)} items"
        )
        
        return filtered
    
    def _apply_boosting(
        self,
        results: List[Dict[str, Any]],
        user_preferences: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Boost similarity scores for exact metadata matches.
        
        WHY boosting vs filtering:
        - Filtering removes items (binary)
        - Boosting rewards matches while keeping all results
        - Gives users choice even if not perfect match
        
        WHY these boost amounts:
        - Small boosts (5-10%) preserve base similarity ranking
        - Multiple matches accumulate (job_level + type = 15% boost)
        - Never exceeds 1.0 (capped for consistency)
        
        Args:
            results: Assessment results
            user_preferences: User preferences for boosting
        
        Returns:
            Results with adjusted similarity scores
        """
        boosted = []
        
        for item in results:
            adjusted_item = item.copy()
            original_score = item.get('similarity_score', 0.0)
            boost = 0.0
            
            # Boost for job_level match
            user_job_level = user_preferences.get('job_level')
            if user_job_level:
                # Normalize to list
                if isinstance(user_job_level, str):
                    user_levels = [user_job_level.lower()]
                else:
                    user_levels = [l.lower() for l in user_job_level]
                
                item_levels = item.get('job_level', [])
                
                # Check for match
                if any(level in item_levels for level in user_levels):
                    boost += 0.05  # 5% boost for level match
            
            # Boost for assessment_type match
            user_type = user_preferences.get('assessment_type')
            if user_type:
                item_type = item.get('assessment_type', '')
                if item_type.lower() == user_type.lower():
                    boost += 0.10  # 10% boost for type match
            
            # Apply boost (cap at 1.0)
            adjusted_score = min(original_score + boost, 1.0)
            
            # Store both scores for transparency
            adjusted_item['original_similarity_score'] = original_score
            adjusted_item['similarity_score'] = adjusted_score
            if boost > 0:
                adjusted_item['boost_applied'] = boost
            
            boosted.append(adjusted_item)
        
        return boosted
    
    def _sort_by_score(
        self,
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Sort results by similarity score (descending).
        
        WHY re-sort after boosting:
        - Boosting may change relative rankings
        - Highest score = best recommendation
        - Deterministic ordering (important for evaluation)
        
        Args:
            results: Assessment results with similarity scores
        
        Returns:
            Sorted results (best first)
        """
        # Sort by similarity_score, descending (highest first)
        sorted_results = sorted(
            results,
            key=lambda x: x.get('similarity_score', 0.0),
            reverse=True
        )
        
        return sorted_results


# Convenience function for end-to-end recommendation
def get_recommendations(
    retrieval_results: List[Dict[str, Any]],
    user_filters: Optional[Dict[str, Any]] = None,
    apply_boosting: bool = True
) -> List[Dict[str, Any]]:
    """
    Generate recommendations from retrieval results.
    
    Args:
        retrieval_results: Results from FAISS retrieval
        user_filters: Optional filters (job_level, assessment_type)
        apply_boosting: Whether to boost scores for metadata matches
    
    Returns:
        Final ranked recommendations
    """
    recommender = Recommender()
    return recommender.recommend(retrieval_results, user_filters, apply_boosting)
