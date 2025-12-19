"""
Vector store service using FAISS for similarity search.
Handles index creation, loading, saving, and searching.
"""
import numpy as np
import faiss
from pathlib import Path
from typing import List, Tuple, Optional
from app.core.logging import logger
from app.core.config import get_settings


class VectorStore:
    """FAISS-based vector store for similarity search."""
    
    def __init__(self, index_path: str = None, dimension: int = None):
        """
        Initialize vector store.
        
        Args:
            index_path: Path to save/load FAISS index
            dimension: Embedding dimension
        """
        self.settings = get_settings()
        self.index_path = index_path or self.settings.FAISS_INDEX_PATH
        self.dimension = dimension or self.settings.EMBEDDING_DIMENSION
        self.index: Optional[faiss.Index] = None
        
    def create_index(self, embeddings: np.ndarray, use_gpu: bool = False):
        """
        Create FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings (N x dimension)
            use_gpu: Whether to use GPU (if available)
        """
        n_vectors, dim = embeddings.shape
        logger.info(f"Creating FAISS index for {n_vectors} vectors of dimension {dim}")
        
        # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
        # For larger datasets, consider IndexIVFFlat or IndexHNSWFlat
        if n_vectors < 10000:
            # Simple flat index for small datasets
            self.index = faiss.IndexFlatIP(dim)
        else:
            # For larger datasets, use IVF with clustering
            nlist = min(100, n_vectors // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            
            # Train the index
            logger.info(f"Training IVF index with {nlist} clusters")
            self.index.train(embeddings)
        
        # Add vectors to index
        self.index.add(embeddings)
        logger.info(f"FAISS index created with {self.index.ntotal} vectors")
        
        # Use GPU if requested and available
        if use_gpu and faiss.get_num_gpus() > 0:
            logger.info("Moving index to GPU")
            self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, self.index)
    
    def save_index(self, path: str = None):
        """
        Save FAISS index to disk.
        
        Args:
            path: Path to save index (defaults to self.index_path)
        """
        if self.index is None:
            logger.error("No index to save")
            return
        
        save_path = Path(path or self.index_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # If GPU index, move to CPU before saving
        index_to_save = self.index
        if hasattr(self.index, 'index'):  # GPU index
            index_to_save = faiss.index_gpu_to_cpu(self.index)
        
        faiss.write_index(index_to_save, str(save_path))
        logger.info(f"FAISS index saved to {save_path}")
    
    def load_index(self, path: str = None) -> bool:
        """
        Load FAISS index from disk.
        
        Args:
            path: Path to load index from (defaults to self.index_path)
            
        Returns:
            True if loaded successfully, False otherwise
        """
        load_path = Path(path or self.index_path)
        
        if not load_path.exists():
            logger.warning(f"Index file not found: {load_path}")
            return False
        
        try:
            self.index = faiss.read_index(str(load_path))
            logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors from {load_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            return False
    
    def search(
        self, 
        query_vector: np.ndarray, 
        top_k: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding (1 x dimension or dimension)
            top_k: Number of results to return
            
        Returns:
            Tuple of (distances, indices)
        """
        if self.index is None:
            raise ValueError("Index not initialized. Create or load an index first.")
        
        # Ensure 2D shape
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)
        
        # Ensure top_k doesn't exceed index size
        top_k = min(top_k, self.index.ntotal)
        
        # Search
        distances, indices = self.index.search(query_vector, top_k)
        
        logger.debug(f"Search returned {len(indices[0])} results")
        return distances, indices
    
    def get_index_size(self) -> int:
        """
        Get number of vectors in index.
        
        Returns:
            Number of vectors
        """
        if self.index is None:
            return 0
        return self.index.ntotal
