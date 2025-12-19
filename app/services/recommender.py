"""
Recommendation service - orchestrates catalog, embeddings, and vector search.
Pure business logic layer.
"""
from typing import List, Dict
from app.core.logging import logger
from app.core.config import get_settings
from app.services.catalog_loader import CatalogLoader
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.utils.text_cleaner import clean_text


class Recommender:
    """
    Core recommendation engine.
    Orchestrates catalog loading, embedding, and similarity search.
    """
    
    def __init__(self):
        """Initialize recommender with all required services."""
        self.settings = get_settings()
        
        # Initialize services
        self.catalog_loader = CatalogLoader()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        
        # Product metadata
        self.product_metadata: List[Dict] = []
        
        # Initialize
        self._initialize()
    
    def _initialize(self):
        """Initialize by loading or building index."""
        # Try to load existing index
        if self.vector_store.load_index():
            logger.info("Loaded existing FAISS index")
            # Load metadata
            self.catalog_loader.load()
            self.product_metadata = self.catalog_loader.get_product_metadata()
        else:
            logger.info("Building new FAISS index")
            self.build_index()
    
    def build_index(self):
        """
        Build FAISS index from catalog data.
        This should typically be done offline via scripts/build_index.py
        """
        logger.info("Building FAISS index from catalog")
        
        # Load catalog
        self.catalog_loader.load()
        self.product_metadata = self.catalog_loader.get_product_metadata()
        
        # Get product texts
        product_texts = self.catalog_loader.get_product_texts()
        logger.info(f"Generating embeddings for {len(product_texts)} products")
        
        # Generate embeddings
        embeddings = self.embedding_service.encode(product_texts)
        
        # Create and save index
        self.vector_store.create_index(embeddings)
        self.vector_store.save_index()
        
        logger.info("FAISS index built and saved successfully")
    
    def recommend(self, query: str, top_k: int = None) -> List[Dict]:
        """
        Get product recommendations for a query.
        
        Args:
            query: User query (job description, requirements, etc.)
            top_k: Number of recommendations to return
            
        Returns:
            List of product recommendations with similarity scores
        """
        if top_k is None:
            top_k = self.settings.TOP_K_RESULTS
        
        logger.info(f"Getting {top_k} recommendations for query: {query[:100]}")
        
        # Clean query text
        cleaned_query = clean_text(query)
        
        # Generate query embedding
        query_embedding = self.embedding_service.encode_query(cleaned_query)
        
        # Search vector store
        distances, indices = self.vector_store.search(query_embedding, top_k)
        
        # Convert distances to similarity scores
        # Since we use inner product with normalized vectors, scores are already 0-1
        similarity_scores = distances[0]
        
        # Build recommendations
        recommendations = []
        for idx, score in zip(indices[0], similarity_scores):
            if idx < len(self.product_metadata):
                product = self.product_metadata[idx].copy()
                product['similarity_score'] = float(score)
                recommendations.append(product)
        
        logger.info(f"Returning {len(recommendations)} recommendations")
        return recommendations
    
    def get_index_stats(self) -> Dict:
        """
        Get statistics about the current index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            'index_size': self.vector_store.get_index_size(),
            'catalog_size': len(self.product_metadata),
            'embedding_dimension': self.embedding_service.get_dimension()
        }
