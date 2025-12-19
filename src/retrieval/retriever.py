"""
FAISS Retrieval Service

Responsibility:
- Load persisted FAISS index and metadata
- Embed user query text
- Perform similarity search
- Return ranked assessment recommendations
- No API or UI logic here

Design Decisions:
- Uses same embedding model as index generation (consistency)
- FAISS for fast, deterministic similarity search
- Returns similarity scores for explainability
- Lazy loading of resources (efficient initialization)
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

# FAISS import
try:
    import faiss
except ImportError:
    raise ImportError(
        "FAISS not installed. Install with: pip install faiss-cpu"
    )

# Sentence transformers for query embedding
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers not installed. "
        "Install with: pip install sentence-transformers"
    )

# Internal imports
from src.config.embedding_config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    EMBEDDINGS_METADATA_PATH,
    DEFAULT_TOP_K
)

# Setup logging
logger = logging.getLogger(__name__)


class Retriever:
    """
    Semantic retrieval service using FAISS vector search.
    
    Pipeline:
    1. Load FAISS index (one-time, cached)
    2. Load metadata mapping (one-time, cached)
    3. Embed query text (per-query)
    4. FAISS similarity search (per-query)
    5. Map results to catalog items (per-query)
    
    WHY FAISS search:
    - Exact nearest neighbor search (IndexFlatL2)
    - Deterministic results (reproducible rankings)
    - Fast for small catalogs (<10K items)
    - No approximation errors
    - Sub-millisecond search latency
    
    WHY this architecture:
    - Lazy loading (fast initialization)
    - Cached resources (efficient for multiple queries)
    - Same embedding model as indexing (consistency)
    - Separation of concerns (retrieval only, no API logic)
    """
    
    def __init__(
        self,
        index_path: str = FAISS_INDEX_PATH,
        metadata_path: str = EMBEDDINGS_METADATA_PATH,
        model_name: str = EMBEDDING_MODEL,
        top_k: int = DEFAULT_TOP_K
    ):
        """
        Initialize the retrieval service.
        
        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata JSON file
            model_name: Embedding model identifier
            top_k: Default number of results to return
        """
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.model_name = model_name
        self.default_top_k = top_k
        
        # Will be populated on first use (lazy loading)
        self._faiss_index: Optional[faiss.Index] = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._catalog_items: Optional[List[Dict[str, Any]]] = None
        self._embedding_model: Optional[SentenceTransformer] = None
        
        logger.info(
            f"Initialized Retriever with index: {index_path}, "
            f"model: {model_name}, default_top_k: {top_k}"
        )
    
    def _load_faiss_index(self) -> None:
        """
        Load FAISS index from disk.
        
        WHY lazy loading:
        - Index file is large (~MB for small catalogs)
        - Only load when actually needed for search
        - Cached after first load (efficient for multiple queries)
        
        Raises:
            FileNotFoundError: If index file doesn't exist
            RuntimeError: If index loading fails
        """
        if self._faiss_index is not None:
            return  # Already loaded
        
        logger.info(f"Loading FAISS index from: {self.index_path}")
        
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(
                f"FAISS index not found: {self.index_path}. "
                "Run embedding generation first (src/embeddings/embedder.py)"
            )
        
        try:
            self._faiss_index = faiss.read_index(self.index_path)
            logger.info(
                f"FAISS index loaded: {self._faiss_index.ntotal} vectors, "
                f"dimension: {self._faiss_index.d}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load FAISS index: {e}")
    
    def _load_metadata(self) -> None:
        """
        Load metadata mapping from JSON.
        
        WHY separate metadata:
        - FAISS only stores vectors, not item data
        - Metadata maps index positions to catalog items
        - JSON format is human-readable and debuggable
        
        Raises:
            FileNotFoundError: If metadata file doesn't exist
            RuntimeError: If metadata loading/parsing fails
        """
        if self._metadata is not None:
            return  # Already loaded
        
        logger.info(f"Loading metadata from: {self.metadata_path}")
        
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(
                f"Metadata not found: {self.metadata_path}. "
                "Run embedding generation first (src/embeddings/embedder.py)"
            )
        
        try:
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self._metadata = json.load(f)
            
            # Extract catalog items list
            self._catalog_items = self._metadata.get('items', [])
            
            logger.info(
                f"Metadata loaded: {len(self._catalog_items)} items, "
                f"model: {self._metadata.get('model')}"
            )
            
            # Validate consistency
            if self._faiss_index and self._faiss_index.ntotal != len(self._catalog_items):
                logger.warning(
                    f"Index size ({self._faiss_index.ntotal}) != "
                    f"metadata size ({len(self._catalog_items)})"
                )
        
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse metadata JSON: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load metadata: {e}")
    
    def _get_embedding_model(self) -> SentenceTransformer:
        """
        Lazy-load the embedding model.
        
        WHY same model as indexing:
        - Embeddings must be in same vector space
        - Different models = incompatible vectors
        - Consistency critical for accurate similarity
        
        Returns:
            Loaded SentenceTransformer model
        """
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._embedding_model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded for query encoding")
        
        return self._embedding_model
    
    def _embed_query(self, query_text: str) -> np.ndarray:
        """
        Convert query text to embedding vector.
        
        WHY normalize:
        - Must match catalog embedding normalization
        - Enables L2 distance to approximate cosine similarity
        - Consistent with index generation process
        
        Args:
            query_text: Semantic query text (from query_builder)
        
        Returns:
            Normalized embedding vector (1D array)
        """
        logger.info(f"Embedding query: '{query_text[:100]}...'")
        
        model = self._get_embedding_model()
        
        # Encode with normalization (same as indexing)
        query_embedding = model.encode(
            query_text,
            normalize_embeddings=True  # L2 normalization
        )
        
        logger.info(f"Query embedded: shape={query_embedding.shape}")
        
        return query_embedding
    
    def search(
        self,
        query_text: str,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search for top-K matching assessments.
        
        WHY this search process:
        1. Query embedding ensures query in same vector space
        2. FAISS search finds nearest neighbors (exact, deterministic)
        3. L2 distance on normalized vectors ≈ cosine similarity
        4. Lower distance = higher similarity
        
        Args:
            query_text: Semantic query text (from query_builder)
            top_k: Number of results to return (default from config)
        
        Returns:
            List of assessment dictionaries with similarity scores, ordered by relevance
            
        Example Output:
            [
                {
                    'assessment_id': 'shl-001',
                    'assessment_name': 'verify cognitive ability',
                    'similarity_score': 0.95,
                    'distance': 0.05,
                    ...  # all catalog item fields
                },
                ...
            ]
        
        Raises:
            RuntimeError: If index or metadata not loaded
        """
        # Use default top_k if not specified
        if top_k is None:
            top_k = self.default_top_k
        
        logger.info(f"Starting search for top-{top_k} results")
        
        # Ensure resources are loaded
        self._load_faiss_index()
        self._load_metadata()
        
        if self._faiss_index is None or self._catalog_items is None:
            raise RuntimeError("Index or metadata not loaded")
        
        # Ensure top_k doesn't exceed catalog size
        max_k = self._faiss_index.ntotal
        if top_k > max_k:
            logger.warning(f"top_k ({top_k}) > catalog size ({max_k}), using {max_k}")
            top_k = max_k
        
        # Step 1: Embed query
        query_embedding = self._embed_query(query_text)
        
        # Step 2: Prepare query for FAISS (needs 2D array, float32)
        query_vector = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Step 3: FAISS search
        # Returns: distances (L2), indices (positions in index)
        logger.info("Performing FAISS search...")
        distances, indices = self._faiss_index.search(query_vector, top_k)
        
        # distances and indices are 2D arrays (batch_size x k)
        # Extract first row (our single query)
        distances = distances[0]  # 1D array of distances
        indices = indices[0]      # 1D array of indices
        
        logger.info(f"Search complete: found {len(indices)} results")
        
        # Step 4: Map indices to catalog items and add scores
        results = []
        for idx, distance in zip(indices, distances):
            # Get catalog item by index
            if 0 <= idx < len(self._catalog_items):
                item = self._catalog_items[idx].copy()
                
                # Add similarity metrics
                # L2 distance on normalized vectors: lower = more similar
                # Convert to similarity score: 1 / (1 + distance)
                # Score range: (0, 1], where 1 = identical
                item['distance'] = float(distance)
                item['similarity_score'] = float(1.0 / (1.0 + distance))
                
                results.append(item)
            else:
                logger.warning(f"Invalid index {idx} returned from FAISS")
        
        logger.info(f"Returning {len(results)} results")
        
        # Log top result for inspection
        if results:
            top_result = results[0]
            logger.info(
                f"Top result: {top_result.get('assessment_name')} "
                f"(score: {top_result.get('similarity_score'):.4f})"
            )
        
        return results
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about loaded index and metadata.
        
        Returns:
            Dictionary with index information
        """
        self._load_faiss_index()
        self._load_metadata()
        
        return {
            'total_items': self._faiss_index.ntotal if self._faiss_index else 0,
            'dimension': self._faiss_index.d if self._faiss_index else 0,
            'model': self._metadata.get('model') if self._metadata else None,
            'index_type': type(self._faiss_index).__name__ if self._faiss_index else None
        }


# Convenience function for one-line search
def search(query_text: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
    """
    Perform semantic search with default configuration.
    
    Args:
        query_text: Semantic query text
        top_k: Number of results to return
    
    Returns:
        List of matching assessments with scores
    """
    retriever = Retriever()
    return retriever.search(query_text, top_k)
