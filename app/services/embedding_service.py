"""
Embedding service for converting text to vectors.
Pure business logic - no API dependencies.
"""
import numpy as np
from typing import List, Union
from app.core.logging import logger
from app.core.config import get_settings


class EmbeddingService:
    """Service for generating text embeddings using sentence transformers."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize embedding service.
        
        Args:
            model_name: Name of sentence transformer model
        """
        self.settings = get_settings()
        self.model_name = model_name or self.settings.EMBEDDING_MODEL
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
            
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            logger.warning("Using mock embeddings for testing")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise
    
    def encode(self, text: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for text.
        
        Args:
            text: Single text string or list of texts
            batch_size: Batch size for processing
            
        Returns:
            Numpy array of embeddings (float32)
        """
        if self.model is None:
            # Mock embeddings for testing without sentence-transformers
            logger.warning("Using mock embeddings (model not loaded)")
            if isinstance(text, str):
                return np.random.rand(self.settings.EMBEDDING_DIMENSION).astype('float32')
            else:
                return np.random.rand(
                    len(text), 
                    self.settings.EMBEDDING_DIMENSION
                ).astype('float32')
        
        try:
            embeddings = self.model.encode(
                text,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=len(text) > 100 if isinstance(text, list) else False,
                normalize_embeddings=True  # L2 normalization for better similarity
            )
            
            # Ensure float32 for FAISS compatibility
            embeddings = embeddings.astype('float32')
            
            logger.debug(f"Generated embeddings with shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text
            
        Returns:
            Numpy array of query embedding (2D: 1 x dimension)
        """
        embedding = self.encode(query)
        
        # Ensure 2D shape for FAISS
        if len(embedding.shape) == 1:
            embedding = embedding.reshape(1, -1)
        
        return embedding
    
    def get_dimension(self) -> int:
        """
        Get embedding dimension.
        
        Returns:
            Embedding dimension
        """
        return self.settings.EMBEDDING_DIMENSION
