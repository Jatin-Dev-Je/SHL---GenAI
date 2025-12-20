"""
Build FAISS index from scraped SHL catalog data.

This script demonstrates that the pipeline can ingest live scraped data
from the web scraper, without modifying the existing production index.

Outputs:
- data/processed/scraped_catalog.index (FAISS index)
- data/processed/scraped_embeddings_metadata.json (metadata)
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import pandas as pd
from src.embeddings.embedder import EmbeddingGenerator
from src.embeddings.text_builder import TextBuilder
from src.config.embedding_config import EMBEDDING_MODEL

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_scraped_catalog(csv_path: str = "data/raw/shl_catalog_scraped.csv") -> list:
    """
    Load scraped catalog and convert to standard schema.
    
    Args:
        csv_path: Path to scraped catalog CSV
        
    Returns:
        List of dictionaries with normalized schema
    """
    logger.info(f"Loading scraped catalog from: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} products from scraped catalog")
    
    # Convert to standard schema (matching CatalogLoader output)
    catalog_items = []
    for idx, row in df.iterrows():
        item = {
            'assessment_id': f"SCRAPED-{idx+1:03d}",  # Generate IDs
            'assessment_name': row.get('product_name', '').lower(),
            'description': row.get('description', '').lower(),
            'assessment_type': row.get('assessment_type', 'general').lower(),
            'duration_minutes': str(row.get('duration_minutes', '30')),
            'skills_measured': [],  # Not available in scraped data
            'job_levels': [],  # Not available in scraped data
            'url': row.get('url', '')
        }
        catalog_items.append(item)
    
    logger.info(f"Converted {len(catalog_items)} items to standard schema")
    return catalog_items


def main():
    """Main execution function."""
    logger.info("=" * 70)
    logger.info("BUILD FAISS INDEX FROM SCRAPED DATA")
    logger.info("=" * 70)
    logger.info("⚠️  This creates a SEPARATE index (scraped_catalog.index)")
    logger.info("⚠️  Original catalog.index will NOT be modified")
    logger.info("=" * 70)
    
    # Load scraped catalog
    catalog_items = load_scraped_catalog()
    
    # Build texts for embedding
    logger.info("Building embedding texts...")
    text_builder = TextBuilder()
    texts = [text_builder.build_embedding_text(item) for item in catalog_items]
    logger.info(f"Built {len(texts)} embedding texts")
    
    # Sample text preview
    logger.info("Sample embedding text:")
    logger.info(texts[0][:200] + "...")
    
    # Save normalized scraped catalog to temp CSV
    temp_csv_path = "data/raw/shl_catalog_scraped_normalized.csv"
    df_normalized = pd.DataFrame(catalog_items)
    if 'skills' not in df_normalized.columns:
        df_normalized['skills'] = ''
    if 'job_roles' not in df_normalized.columns:
        df_normalized['job_roles'] = ''
    if 'job_levels' not in df_normalized.columns:
        df_normalized['job_levels'] = ''
    if 'job_level' not in df_normalized.columns:
        df_normalized['job_level'] = ''
    if 'languages' not in df_normalized.columns:
        df_normalized['languages'] = ''
    if 'remote_proctored' not in df_normalized.columns:
        df_normalized['remote_proctored'] = ''
    if 'adaptive' not in df_normalized.columns:
        df_normalized['adaptive'] = ''
    df_normalized.to_csv(temp_csv_path, index=False)
    logger.info(f"Saved normalized scraped catalog to: {temp_csv_path}")

    # Generate embeddings and build FAISS index
    logger.info("Generating embeddings and building FAISS index...")
    embedder = EmbeddingGenerator(
        catalog_path=temp_csv_path,
        model_name=EMBEDDING_MODEL,
        batch_size=32
    )
    
    # Run embedding generation
    embedder.run()
    
    logger.info("=" * 70)
    logger.info("✅ SCRAPED INDEX BUILD COMPLETE")
    logger.info("=" * 70)
    logger.info("Output files:")
    logger.info("  - data/processed/scraped_catalog.index")
    logger.info("  - data/processed/scraped_embeddings_metadata.json")
    logger.info("=" * 70)
    logger.info("✅ Original index files UNCHANGED:")
    logger.info("  - data/processed/catalog.index")
    logger.info("  - data/processed/embeddings_metadata.json")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
