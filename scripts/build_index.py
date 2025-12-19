"""
Build FAISS index offline from SHL catalog.
This script should be run to pre-build the index before starting the API.
Also generates sample catalog if not exists.

Usage:
    python scripts/build_index.py
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.catalog_loader import CatalogLoader
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.core.logging import logger, setup_logger
from app.core.config import get_settings
import numpy as np
import pandas as pd


def generate_sample_catalog(output_path: str):
    """
    Generate sample SHL catalog data.
    
    Args:
        output_path: Path to save catalog CSV
    """
    logger.info("Generating sample SHL catalog data...")
    
    catalog_data = {
        'product_id': [
            'OPQ32', 'MQ', 'VMG', 'ORT', 'CCSQ',
            'WAVE', 'SJT', 'VERIFY', 'TLCP', 'DMG'
        ],
        'product_name': [
            'OPQ32 Personality Assessment',
            'Motivation Questionnaire',
            'Verbal & Numerical Reasoning',
            'Occupational Reasoning Tests',
            'Customer Contact Styles Questionnaire',
            'WAVE Professional Styles',
            'Situational Judgment Tests',
            'Verify Interactive',
            'Team Leadership Competency Profile',
            'Dynamic Managerial Grid'
        ],
        'description': [
            'Comprehensive personality questionnaire measuring 32 personality characteristics',
            'Assessment of individual motivation and what drives workplace behavior',
            'Tests of verbal and numerical reasoning abilities for selection',
            'Suite of cognitive ability tests for occupational settings',
            'Measures customer service orientation and interaction styles',
            'Assessment of professional work styles and preferences',
            'Scenario-based tests measuring judgment in work situations',
            'Interactive ability tests with engaging interface',
            'Assessment of leadership competencies for team leaders',
            'Grid-based assessment of managerial capabilities'
        ],
        'category': [
            'Personality', 'Motivation', 'Ability', 'Ability', 'Personality',
            'Personality', 'Judgment', 'Ability', 'Leadership', 'Leadership'
        ],
        'target_audience': [
            'Professional roles', 'All levels', 'Graduate/Professional',
            'All levels', 'Customer service', 'Professional',
            'All levels', 'Graduate', 'Managers', 'Senior managers'
        ],
        'duration_minutes': [
            30, 25, 35, 40, 15, 20, 45, 30, 25, 20
        ]
    }
    
    df = pd.DataFrame(catalog_data)
    
    # Ensure directory exists
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_file, index=False)
    logger.info(f"✓ Generated catalog with {len(df)} products at {output_file}")
    
    return df


def build_index():
    """Build FAISS index from catalog data."""
    # Setup logger
    setup_logger(level="INFO")
    logger.info("=" * 60)
    logger.info("Building FAISS Index for SHL Product Recommendations")
    logger.info("=" * 60)
    
    settings = get_settings()
    
    # Step 1: Load or generate catalog
    logger.info("\n[1/4] Loading product catalog...")
    catalog_loader = CatalogLoader()
    
    try:
        catalog_df = catalog_loader.load()
        logger.info(f"✓ Loaded {len(catalog_df)} products")
    except FileNotFoundError:
        logger.warning("Catalog not found, generating sample data...")
        catalog_df = generate_sample_catalog(settings.CATALOG_PATH)
        logger.info(f"✓ Generated {len(catalog_df)} products")
    
    # Step 2: Extract product texts
    logger.info("\n[2/4] Extracting product texts...")
    product_texts = catalog_loader.get_product_texts()
    logger.info(f"✓ Extracted {len(product_texts)} product descriptions")
    
    # Step 3: Generate embeddings
    logger.info("\n[3/4] Generating embeddings...")
    logger.info(f"Using model: {settings.EMBEDDING_MODEL}")
    
    embedding_service = EmbeddingService()
    embeddings = embedding_service.encode(product_texts, batch_size=32)
    
    logger.info(f"✓ Generated embeddings with shape: {embeddings.shape}")
    logger.info(f"  - Dimension: {embeddings.shape[1]}")
    logger.info(f"  - Dtype: {embeddings.dtype}")
    
    # Step 4: Create and save FAISS index
    logger.info("\n[4/4] Creating FAISS index...")
    
    vector_store = VectorStore()
    vector_store.create_index(embeddings)
    
    logger.info(f"✓ Created FAISS index with {vector_store.get_index_size()} vectors")
    
    # Save index
    vector_store.save_index()
    logger.info(f"✓ Saved index to: {settings.FAISS_INDEX_PATH}")
    
    # Save embeddings (optional, for debugging)
    embeddings_path = Path(settings.FAISS_INDEX_PATH).parent / "catalog_embeddings.npy"
    np.save(embeddings_path, embeddings)
    logger.info(f"✓ Saved embeddings to: {embeddings_path}")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("✓ INDEX BUILD COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Products indexed: {vector_store.get_index_size()}")
    logger.info(f"Embedding dimension: {embeddings.shape[1]}")
    logger.info(f"Index file: {settings.FAISS_INDEX_PATH}")
    logger.info(f"\nYou can now start the API with: python app/main.py")
    
    return True


if __name__ == "__main__":
    success = build_index()
    sys.exit(0 if success else 1)
