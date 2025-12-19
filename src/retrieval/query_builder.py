"""
Query Text Builder

Responsibility:
- Convert structured user input into semantic query text for embeddings
- Build natural-language representation of user requirements
- No embedding generation or FAISS logic here

Design Rationale:
- Semantic query text improves embedding quality vs. keyword lists
- Natural language structure matches how catalog embeddings were built
- Consistent text format enables better similarity matching
- Graceful handling of optional fields prevents empty queries
"""

from typing import Dict, Any, List, Optional


class QueryBuilder:
    """
    Builds semantic query text from structured user input.
    
    WHY semantic query text:
    - Embedding models work better with natural language vs. keywords
    - Matches the structured text format used for catalog embeddings
    - Enables semantic similarity matching (not just keyword matching)
    - Provides context for better recommendations
    
    Example:
        Input: {
            'job_role': 'software engineer',
            'job_level': 'entry',
            'skills': ['python', 'problem solving']
        }
        Output: "Looking for assessments for: software engineer. 
                 Job level: entry. Required skills: python, problem solving"
    """
    
    @staticmethod
    def build_query_text(user_input: Dict[str, Any]) -> str:
        """
        Convert structured user input into semantic query text.
        
        WHY this structure:
        - Mirrors catalog text structure (consistent format = better matching)
        - Natural language improves embedding quality
        - Clear semantic sections help model understand intent
        
        Args:
            user_input: Dictionary with user requirements
                - job_role (str, optional): Target job role
                - job_level (str or list, optional): Job level(s)
                - skills (list, optional): Required skills
                - assessment_type (str, optional): Assessment type preference
                - remote_proctored (bool, optional): Remote proctoring requirement
        
        Returns:
            Natural language query string ready for embedding
        
        Example Input:
            {
                'job_role': 'software engineer',
                'job_level': 'entry',
                'skills': ['python', 'algorithms'],
                'assessment_type': 'technical'
            }
        
        Example Output:
            "Looking for assessments for: software engineer. Job level: entry. 
            Required skills: python, algorithms. Assessment type: technical"
        """
        # Extract fields with defaults
        job_role = user_input.get('job_role', '')
        job_level = user_input.get('job_level', '')
        skills = user_input.get('skills', [])
        assessment_type = user_input.get('assessment_type', '')
        remote_proctored = user_input.get('remote_proctored', None)
        
        # Build natural language query parts
        parts = []
        
        # Start with intent statement
        parts.append("Looking for assessments")
        
        # 1. Job role (primary context)
        if job_role:
            if isinstance(job_role, str):
                parts.append(f"for: {job_role.lower()}")
            elif isinstance(job_role, list):
                roles_text = ", ".join([r.lower() for r in job_role])
                parts.append(f"for: {roles_text}")
        
        # 2. Job level (contextual filter)
        if job_level:
            if isinstance(job_level, str):
                parts.append(f"Job level: {job_level.lower()}")
            elif isinstance(job_level, list):
                levels_text = ", ".join([l.lower() for l in job_level])
                parts.append(f"Job levels: {levels_text}")
        
        # 3. Skills (high-value matching criteria)
        if skills and isinstance(skills, list) and len(skills) > 0:
            # Convert to lowercase and join
            skills_clean = [s.lower() for s in skills if s]
            if skills_clean:
                skills_text = ", ".join(skills_clean)
                parts.append(f"Required skills: {skills_text}")
        
        # 4. Assessment type (categorical preference)
        if assessment_type:
            parts.append(f"Assessment type: {assessment_type.lower()}")
        
        # 5. Remote proctored (optional boolean filter)
        if remote_proctored is not None:
            if remote_proctored:
                parts.append("Remote proctored: required")
            else:
                parts.append("Remote proctored: not required")
        
        # Join with period + space for natural language structure
        # This matches the catalog text format
        query_text = ". ".join(parts)
        
        # Ensure query ends with period for consistency
        if not query_text.endswith('.'):
            query_text += '.'
        
        return query_text
    
    @staticmethod
    def build_from_text(query_text: str) -> str:
        """
        Build query from plain text string (simple passthrough with cleanup).
        
        WHY this method:
        - Allows users to provide free-form text queries
        - Simple cleanup (lowercase, trim) for consistency
        - No structured parsing needed
        
        Args:
            query_text: Plain text query from user
        
        Returns:
            Cleaned query text ready for embedding
        """
        # Simple cleanup
        cleaned = query_text.strip().lower()
        
        # Add context prefix if not present
        if not cleaned.startswith('looking for'):
            cleaned = f"Looking for assessments: {cleaned}"
        
        # Ensure ends with period
        if not cleaned.endswith('.'):
            cleaned += '.'
        
        return cleaned
    
    @staticmethod
    def validate_input(user_input: Dict[str, Any]) -> bool:
        """
        Validate that user input has at least one meaningful field.
        
        WHY validation:
        - Prevents empty queries (no meaningful results)
        - Early error detection (better UX)
        - Ensures at least some search criteria provided
        
        Args:
            user_input: User requirements dictionary
        
        Returns:
            True if input is valid (has at least one field), False otherwise
        """
        if not user_input:
            return False
        
        # Check if at least one meaningful field is provided
        meaningful_fields = [
            'job_role', 'job_level', 'skills', 'assessment_type'
        ]
        
        for field in meaningful_fields:
            value = user_input.get(field)
            
            # Check for non-empty string
            if isinstance(value, str) and value.strip():
                return True
            
            # Check for non-empty list
            if isinstance(value, list) and len(value) > 0:
                return True
        
        return False


# Convenience function for quick query building
def build_query(user_input: Dict[str, Any]) -> str:
    """
    Quick helper to build query text from structured input.
    
    Args:
        user_input: Dictionary with user requirements
    
    Returns:
        Semantic query text string
    
    Raises:
        ValueError: If input is invalid (no meaningful fields)
    """
    if not QueryBuilder.validate_input(user_input):
        raise ValueError(
            "Invalid input: must provide at least one of: "
            "job_role, job_level, skills, or assessment_type"
        )
    
    return QueryBuilder.build_query_text(user_input)


def build_query_from_text(query_text: str) -> str:
    """
    Quick helper to build query from plain text.
    
    Args:
        query_text: Plain text query string
    
    Returns:
        Cleaned semantic query text
    
    Raises:
        ValueError: If text is empty
    """
    if not query_text or not query_text.strip():
        raise ValueError("Query text cannot be empty")
    
    return QueryBuilder.build_from_text(query_text)
