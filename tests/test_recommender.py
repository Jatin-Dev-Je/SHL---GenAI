"""
Basic tests for the recommender service.
"""
import pytest
from app.services.recommender import RecommenderService
from app.services.embeddings import EmbeddingService
from app.services.ingestion import DataIngestionService
from app.models.schema import RecommendationRequest, ProductRecommendation


class TestEmbeddingService:
    """Test embedding service."""
    
    def test_embedding_initialization(self):
        """Test that embedding service initializes correctly."""
        service = EmbeddingService()
        assert service is not None
    
    def test_embed_single_text(self):
        """Test embedding a single text."""
        service = EmbeddingService()
        text = "leadership assessment tools"
        embedding = service.embed_text(text)
        
        assert embedding is not None
        assert len(embedding.shape) == 1
        assert embedding.shape[0] > 0
    
    def test_embed_query(self):
        """Test embedding a query."""
        service = EmbeddingService()
        query = "personality assessment"
        embedding = service.embed_query(query)
        
        assert embedding is not None
        assert len(embedding.shape) == 2
        assert embedding.shape[0] == 1


class TestDataIngestionService:
    """Test data ingestion service."""
    
    def test_service_initialization(self):
        """Test that service initializes correctly."""
        service = DataIngestionService()
        assert service is not None


class TestRecommenderService:
    """Test recommender service."""
    
    @pytest.fixture
    def mock_catalog(self, tmp_path):
        """Create a mock catalog CSV for testing."""
        import pandas as pd
        from pathlib import Path
        
        catalog_data = {
            'product_id': ['P001', 'P002', 'P003'],
            'product_name': ['OPQ32', 'MQ Assessment', 'Leadership Test'],
            'description': [
                'Personality assessment for workplace',
                'Motivation questionnaire',
                'Leadership skills evaluation'
            ],
            'category': ['Personality', 'Motivation', 'Leadership']
        }
        
        df = pd.DataFrame(catalog_data)
        catalog_path = tmp_path / "test_catalog.csv"
        df.to_csv(catalog_path, index=False)
        
        return str(catalog_path)
    
    def test_get_recommendations(self):
        """Test getting recommendations."""
        # This test will use mock embeddings if sentence-transformers is not installed
        try:
            service = RecommenderService()
            query = "leadership assessment"
            recommendations = service.get_recommendations(query, top_k=3)
            
            assert isinstance(recommendations, list)
            assert len(recommendations) <= 3
            
            if len(recommendations) > 0:
                rec = recommendations[0]
                assert 'product_id' in rec
                assert 'product_name' in rec
                assert 'description' in rec
                assert 'similarity_score' in rec
                assert 0 <= rec['similarity_score'] <= 1
                
        except FileNotFoundError:
            # Skip if catalog doesn't exist
            pytest.skip("Catalog file not found")


class TestRecommendationModels:
    """Test Pydantic models."""
    
    def test_recommendation_request(self):
        """Test RecommendationRequest model."""
        request = RecommendationRequest(
            query="leadership tools",
            top_k=5
        )
        
        assert request.query == "leadership tools"
        assert request.top_k == 5
    
    def test_recommendation_request_defaults(self):
        """Test RecommendationRequest with defaults."""
        request = RecommendationRequest(query="test query")
        
        assert request.query == "test query"
        assert request.top_k == 5
    
    def test_product_recommendation(self):
        """Test ProductRecommendation model."""
        product = ProductRecommendation(
            product_id="P001",
            product_name="Test Product",
            description="Test description",
            category="Test Category",
            similarity_score=0.95
        )
        
        assert product.product_id == "P001"
        assert product.product_name == "Test Product"
        assert product.similarity_score == 0.95


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
