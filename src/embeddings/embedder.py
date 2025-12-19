"""
Embedding Generator

Responsibility:
- Load SHL catalog data
- Convert catalog items to embedding text
- Generate vector embeddings using embedding model
- Build FAISS index from embeddings
- Persist index and metadata to disk

Design Decisions:
- Uses pluggable embedding model abstraction (easy to swap providers)
- Separates data loading, text building, and embedding generation
- Batch processing for efficiency
- Clear persistence strategy with metadata tracking
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

# FAISS import (Facebook AI Similarity Search)
try:
    import faiss
except ImportError:
    raise ImportError(
        "FAISS not installed. Install with: pip install faiss-cpu"
    )

# Sentence transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers not installed. "
        "Install with: pip install sentence-transformers"
    )

# Internal imports
from src.data.catalog_loader import load_catalog
from src.embeddings.text_builder import TextBuilder
from src.config.embedding_config import (
    EMBEDDING_MODEL,
    VECTOR_DIMENSION,
    BATCH_SIZE,
    FAISS_INDEX_PATH,
    EMBEDDINGS_METADATA_PATH,
    EMBEDDINGS_DIR
)

# Setup logging
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates and persists embeddings for SHL assessment catalog.
    
    Pipeline:
    1. Load catalog data (via catalog_loader)
    2. Build embedding text (via text_builder)
    3. Generate embeddings (via embedding model)
    4. Create FAISS index
    5. Persist index + metadata
    
    WHY this architecture:
    - Separation of concerns (data → text → embeddings → index)
    - Pluggable embedding model (can swap providers)
    - Batch processing (efficient for large catalogs)
    - Clear persistence (reproducible, inspectable)
    """
    
    def __init__(
        self,
        catalog_path: str,
        model_name: str = EMBEDDING_MODEL,
        batch_size: int = BATCH_SIZE
    ):
        """
        Initialize the embedding generator.
        
        Args:
            catalog_path: Path to SHL catalog CSV file
            model_name: Embedding model identifier (default from config)
            batch_size: Number of items to embed per batch
        """
        self.catalog_path = catalog_path
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Will be populated during generation
        self.catalog_items: List[Dict[str, Any]] = []
        self.embedding_texts: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.Index] = None
        
        # Lazy-load embedding model (only when needed)
        self._embedding_model: Optional[SentenceTransformer] = None
        
        logger.info(f"Initialized EmbeddingGenerator with model: {model_name}")
    
    def _get_embedding_model(self) -> SentenceTransformer:
        """
        Lazy-load the embedding model.
        
        WHY lazy loading:
        - Model loading is expensive (~100MB download + GPU memory)
        - Only load when actually generating embeddings
        - Allows config/testing without model overhead
        
        Returns:
            Loaded SentenceTransformer model
        """
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._embedding_model = SentenceTransformer(self.model_name)
            logger.info(f"Model loaded successfully. Dimension: {VECTOR_DIMENSION}")
        
        return self._embedding_model
    
    def load_catalog(self) -> None:
        """
        Load SHL catalog data from CSV.
        
        Uses catalog_loader module to get normalized dictionaries.
        """
        logger.info(f"Loading catalog from: {self.catalog_path}")
        self.catalog_items = load_catalog(self.catalog_path)
        logger.info(f"Loaded {len(self.catalog_items)} catalog items")
    
    def build_embedding_texts(self) -> None:
        """
        Convert catalog items to structured text for embedding.
        
        Uses text_builder module to create semantic text representations.
        Maintains 1:1 mapping between catalog_items and embedding_texts.
        """
        logger.info("Building embedding texts from catalog items")
        self.embedding_texts = TextBuilder.build_batch_texts(self.catalog_items)
        logger.info(f"Built {len(self.embedding_texts)} embedding texts")
        
        # Log sample text for inspection
        if self.embedding_texts:
            sample_text = self.embedding_texts[0]
            stats = TextBuilder.get_text_stats(sample_text)
            logger.info(
                f"Sample text stats: {stats['word_count']} words, "
                f"{stats['section_count']} sections"
            )
    
    def generate_embeddings(self) -> None:
        """
        Generate vector embeddings from texts using embedding model.
        
        WHY batch processing:
        - sentence-transformers optimized for batches
        - Better GPU/CPU utilization
        - Faster than one-by-one encoding
        
        WHY normalize embeddings:
        - Enables cosine similarity via dot product
        - Standard practice for semantic search
        - Improves FAISS performance
        """
        logger.info(f"Generating embeddings for {len(self.embedding_texts)} texts")
        logger.info(f"Using batch size: {self.batch_size}")
        
        # Get embedding model
        model = self._get_embedding_model()
        
        # Generate embeddings in batches
        # normalize_embeddings=True converts to unit vectors (cosine similarity)
        self.embeddings = model.encode(
            self.embedding_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True  # L2 normalization for cosine similarity
        )
        
        logger.info(
            f"Generated embeddings: shape={self.embeddings.shape}, "
            f"dtype={self.embeddings.dtype}"
        )
        
        # Validate dimension matches config
        if self.embeddings.shape[1] != VECTOR_DIMENSION:
            logger.warning(
                f"Embedding dimension {self.embeddings.shape[1]} "
                f"does not match config {VECTOR_DIMENSION}"
            )
    
    def build_faiss_index(self) -> None:
        """
        Create FAISS index from generated embeddings.
        
        WHY IndexFlatL2:
        - Exact nearest neighbor search (no approximation)
        - Fast for < 10K vectors (our catalog size)
        - Simple and deterministic
        - L2 distance metric (Euclidean distance)
        
        WHY L2 works with normalized embeddings:
        - For normalized vectors: L2 distance ∝ cosine distance
        - arg min L2(a, b) = arg max cos(a, b)
        - Mathematically equivalent for ranking
        
        Future optimization for large catalogs (> 10K):
        - Use IndexIVFFlat (inverted file with clustering)
        - Use IndexHNSW (hierarchical navigable small world)
        """
        if self.embeddings is None:
            raise RuntimeError("Must generate embeddings before building index")
        
        logger.info("Building FAISS index")
        
        # Create flat L2 index
        # For normalized embeddings, L2 distance ranks same as cosine similarity
        self.faiss_index = faiss.IndexFlatL2(VECTOR_DIMENSION)
        
        # Add embeddings to index
        # FAISS expects float32 numpy array
        embeddings_float32 = self.embeddings.astype(np.float32)
        self.faiss_index.add(embeddings_float32)
        
        logger.info(
            f"FAISS index built: {self.faiss_index.ntotal} vectors indexed"
        )
    
    def save_index(self) -> None:
        """
        Persist FAISS index to disk.
        
        WHY file-based persistence:
        - Simple and reliable
        - Easy to inspect and backup
        - Fast loading (memory-mapped)
        - No database overhead
        """
        if self.faiss_index is None:
            raise RuntimeError("Must build FAISS index before saving")
        
        # Create embeddings directory if needed
        os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
        
        logger.info(f"Saving FAISS index to: {FAISS_INDEX_PATH}")
        faiss.write_index(self.faiss_index, FAISS_INDEX_PATH)
        logger.info("FAISS index saved successfully")
    
    def save_metadata(self) -> None:
        """
        Persist metadata mapping index positions to catalog items.
        
        WHY separate metadata:
        - FAISS only stores vectors, not item data
        - Need to map search results back to catalog items
        - JSON format = human-readable and debuggable
        
        Metadata structure:
        {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": 384,
            "total_items": 3,
            "items": [
                {
                    "index": 0,
                    "assessment_id": "shl-001",
                    "assessment_name": "verify cognitive ability",
                    ...
                }
            ]
        }
        """
        if not self.catalog_items:
            raise RuntimeError("No catalog items to save")
        
        logger.info(f"Saving metadata to: {EMBEDDINGS_METADATA_PATH}")
        
        # Build metadata structure
        metadata = {
            "model": self.model_name,
            "dimension": VECTOR_DIMENSION,
            "total_items": len(self.catalog_items),
            "items": [
                {
                    "index": idx,
                    **item  # Include all catalog item fields
                }
                for idx, item in enumerate(self.catalog_items)
            ]
        }
        
        # Save as JSON
        with open(EMBEDDINGS_METADATA_PATH, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Metadata saved: {len(self.catalog_items)} items")
    
    def run(self) -> None:
        """
        Execute the complete embedding generation pipeline.
        
        Pipeline steps:
        1. Load catalog data
        2. Build embedding texts
        3. Generate embeddings
        4. Build FAISS index
        5. Save index
        6. Save metadata
        """
        logger.info("=" * 60)
        logger.info("STARTING EMBEDDING GENERATION PIPELINE")
        logger.info("=" * 60)
        
        self.load_catalog()
        self.build_embedding_texts()
        self.generate_embeddings()
        self.build_faiss_index()
        self.save_index()
        self.save_metadata()
        
        logger.info("=" * 60)
        logger.info("EMBEDDING GENERATION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"FAISS index: {FAISS_INDEX_PATH}")
        logger.info(f"Metadata: {EMBEDDINGS_METADATA_PATH}")


# Convenience function for one-line execution
def generate_embeddings(catalog_path: str) -> None:
    """
    Generate and persist embeddings in one function call.
    
    Args:
        catalog_path: Path to SHL catalog CSV file
    """
    generator = EmbeddingGenerator(catalog_path)
    generator.run()


if __name__ == "__main__":
    # Allow running as script for testing
    import sys
    
    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Get catalog path from args or use default
    catalog_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/shl_catalog.csv"
    
    logger.info(f"Running embedding generation for: {catalog_path}")
    generate_embeddings(catalog_path)
