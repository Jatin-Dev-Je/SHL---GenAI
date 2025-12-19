"""
Configuration management for SHL GenAI Recommender.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings."""
    
    # Application
    APP_NAME: str = "SHL GenAI Recommender"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Data
    CATALOG_PATH: str = "data/raw/shl_catalog.csv"
    
    # Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # FAISS
    FAISS_INDEX_PATH: str = "data/processed/faiss.index"
    TOP_K_RESULTS: int = 5
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
