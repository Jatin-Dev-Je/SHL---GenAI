"""
Embedding Text Builder

Responsibility:
- Convert catalog item dictionaries → structured text for embedding
- Define WHAT information goes into embeddings and WHY
- Ensure deterministic, reproducible text generation
- No embedding generation here (that's embedding_service.py)

Design Rationale:
- Structured concatenation preserves semantic relationships
- Field ordering matches importance for similarity search
- Clear delimiters help LLM models understand structure
"""

from typing import Dict, Any, List


class TextBuilder:
    """
    Builds structured text representations from catalog items for embedding.
    
    Strategy:
    1. Prioritize searchable semantic content (name, description, skills)
    2. Include contextual metadata (job roles, levels, type)
    3. Exclude non-semantic fields (duration, booleans, IDs)
    4. Use natural language structure for better LLM embedding quality
    """
    
    @staticmethod
    def build_embedding_text(catalog_item: Dict[str, Any]) -> str:
        """
        Convert a catalog item dictionary into structured text for embedding.
        
        WHY this structure:
        - Assessment name comes first (highest semantic weight)
        - Description provides detailed context
        - Skills are explicit searchable terms
        - Job roles/levels add contextual relevance
        - Assessment type provides categorical context
        - Duration included for time-based filtering context
        
        WHY we EXCLUDE:
        - assessment_id: Not semantically meaningful for search
        - languages: Could add if multi-language needed (not now)
        - remote_proctored/adaptive: Boolean flags, not semantic
        
        Args:
            catalog_item: Normalized catalog dictionary from CatalogLoader
        
        Returns:
            Structured text string ready for embedding
        
        Example Input:
            {
                'assessment_name': 'verify cognitive ability',
                'description': 'measures critical reasoning...',
                'skills': ['numerical reasoning', 'logical reasoning'],
                'job_roles': ['software engineer', 'data analyst'],
                'job_level': ['entry', 'mid'],
                'assessment_type': 'cognitive',
                'duration_minutes': 36
            }
        
        Example Output:
            "Assessment: verify cognitive ability. Description: measures critical 
            reasoning... Skills: numerical reasoning, logical reasoning. 
            Job Roles: software engineer, data analyst. Job Levels: entry, mid. 
            Type: cognitive. Duration: 36 minutes"
        """
        # Extract fields with fallback to empty values
        name = catalog_item.get('assessment_name', '')
        description = catalog_item.get('description', '')
        skills = catalog_item.get('skills', [])
        job_roles = catalog_item.get('job_roles', [])
        job_levels = catalog_item.get('job_level', [])
        assessment_type = catalog_item.get('assessment_type', '')
        duration = catalog_item.get('duration_minutes', 0)
        
        # Build structured text with clear semantic sections
        # Using natural language structure improves LLM embedding quality
        parts = []
        
        # 1. Assessment name (primary identifier)
        if name:
            parts.append(f"Assessment: {name}")
        
        # 2. Description (detailed semantic content)
        if description:
            parts.append(f"Description: {description}")
        
        # 3. Skills (explicit searchable terms - high value for matching)
        if skills:
            skills_text = ", ".join(skills)
            parts.append(f"Skills: {skills_text}")
        
        # 4. Job roles (contextual relevance)
        if job_roles:
            roles_text = ", ".join(job_roles)
            parts.append(f"Job Roles: {roles_text}")
        
        # 5. Job levels (additional context)
        if job_levels:
            levels_text = ", ".join(job_levels)
            parts.append(f"Job Levels: {levels_text}")
        
        # 6. Assessment type (categorical context)
        if assessment_type:
            parts.append(f"Type: {assessment_type}")
        
        # 7. Duration (time-based context for filtering)
        # Included because users might search for "quick assessment" or "detailed test"
        try:
            duration_int = int(duration)
        except (ValueError, TypeError):
            duration_int = 0
        if duration_int > 0:
            parts.append(f"Duration: {duration_int} minutes")
        
        # Join with period + space for natural language structure
        # This helps LLM models understand section boundaries
        return ". ".join(parts)
    
    @staticmethod
    def build_batch_texts(catalog_items: List[Dict[str, Any]]) -> List[str]:
        """
        Convert multiple catalog items to embedding texts.
        
        WHY batch processing:
        - Enables efficient batch embedding generation
        - Maintains 1:1 mapping between items and texts
        - Allows vectorized operations in embedding service
        
        Args:
            catalog_items: List of normalized catalog dictionaries
        
        Returns:
            List of structured text strings (same order as input)
        """
        return [TextBuilder.build_embedding_text(item) for item in catalog_items]
    
    @staticmethod
    def get_text_stats(text: str) -> Dict[str, int]:
        """
        Get statistics about generated text (useful for validation).
        
        WHY this matters:
        - Embedding models have token limits (e.g., 512 tokens)
        - Very short text = poor embeddings
        - Very long text = truncation issues
        - This helps us validate text quality
        
        Args:
            text: Generated embedding text
        
        Returns:
            Dictionary with character count, word count, section count
        """
        return {
            'char_count': len(text),
            'word_count': len(text.split()),
            'section_count': text.count('. ') + 1  # Number of semantic sections
        }


# Convenience function for single-item text generation
def build_text(catalog_item: Dict[str, Any]) -> str:
    """
    Quick helper to build embedding text from a single catalog item.
    
    Args:
        catalog_item: Normalized catalog dictionary
    
    Returns:
        Structured embedding text
    """
    return TextBuilder.build_embedding_text(catalog_item)
