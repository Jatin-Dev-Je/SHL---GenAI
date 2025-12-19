"""
Catalog loader service for SHL product data.
Handles loading and preprocessing of SHL catalog from CSV.
"""
import pandas as pd
from pathlib import Path
from typing import List, Dict
from app.core.logging import logger
from app.core.config import get_settings


class CatalogLoader:
    """Service for loading and processing SHL catalog data."""
    
    def __init__(self, catalog_path: str = None):
        """
        Initialize catalog loader.
        
        Args:
            catalog_path: Path to catalog CSV file
        """
        self.settings = get_settings()
        self.catalog_path = catalog_path or self.settings.CATALOG_PATH
        self.catalog_df: pd.DataFrame = None
        
    def load(self) -> pd.DataFrame:
        """
        Load SHL catalog data from CSV.
        
        Returns:
            DataFrame containing catalog data
            
        Raises:
            FileNotFoundError: If catalog file doesn't exist
        """
        catalog_file = Path(self.catalog_path)
        
        if not catalog_file.exists():
            logger.error(f"Catalog file not found: {catalog_file}")
            raise FileNotFoundError(f"Catalog file not found: {catalog_file}")
        
        logger.info(f"Loading catalog from {catalog_file}")
        self.catalog_df = pd.read_csv(catalog_file)
        logger.info(f"Loaded {len(self.catalog_df)} products from catalog")
        
        return self.catalog_df
    
    def get_product_texts(self) -> List[str]:
        """
        Extract product text descriptions for embedding.
        Combines multiple fields into rich text representation.
        
        Returns:
            List of product text descriptions
        """
        if self.catalog_df is None:
            self.load()
        
        texts = []
        for _, row in self.catalog_df.iterrows():
            text_parts = []
            
            # Combine relevant fields
            if 'product_name' in row and pd.notna(row['product_name']):
                text_parts.append(str(row['product_name']))
            
            if 'description' in row and pd.notna(row['description']):
                text_parts.append(str(row['description']))
            
            if 'category' in row and pd.notna(row['category']):
                text_parts.append(f"Category: {row['category']}")
            
            if 'target_audience' in row and pd.notna(row['target_audience']):
                text_parts.append(f"For: {row['target_audience']}")
            
            texts.append(' | '.join(text_parts))
        
        logger.info(f"Extracted {len(texts)} product texts for embedding")
        return texts
    
    def get_product_metadata(self) -> List[Dict]:
        """
        Get product metadata for recommendations.
        
        Returns:
            List of product metadata dictionaries
        """
        if self.catalog_df is None:
            self.load()
        
        metadata = []
        for _, row in self.catalog_df.iterrows():
            metadata.append({
                'product_id': row.get('product_id', ''),
                'product_name': row.get('product_name', ''),
                'description': row.get('description', ''),
                'category': row.get('category', ''),
                'target_audience': row.get('target_audience', '')
            })
        
        logger.info(f"Extracted metadata for {len(metadata)} products")
        return metadata
    
    def get_catalog_size(self) -> int:
        """
        Get number of products in catalog.
        
        Returns:
            Number of products
        """
        if self.catalog_df is None:
            self.load()
        
        return len(self.catalog_df)
