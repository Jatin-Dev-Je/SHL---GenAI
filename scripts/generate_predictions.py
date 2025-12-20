"""
Generate predictions CSV for test dataset.

This script:
- Loads test.csv containing queries
- Runs recommendation pipeline using scraped FAISS index
- Selects top ranked assessment per query
- Outputs CSV with columns: query, assessment_url
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import pandas as pd
from src.retrieval.retriever import Retriever
from src.retrieval.query_builder import QueryBuilder

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_test_data(test_path: str = "data/evaluation/test.csv") -> pd.DataFrame:
    """
    Load test queries.
    
    Args:
        test_path: Path to test CSV
        
    Returns:
        DataFrame with test queries
    """
    logger.info(f"Loading test data from: {test_path}")
    df = pd.read_csv(test_path)
    logger.info(f"Loaded {len(df)} test queries")
    return df


def generate_predictions(test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate predictions for test queries.
    
    Args:
        test_df: DataFrame with test queries
        
    Returns:
        DataFrame with columns [query, assessment_url]
    """
    logger.info("=" * 70)
    logger.info("GENERATING PREDICTIONS FOR TEST SET")
    logger.info("=" * 70)
    
    # Initialize retriever with scraped index
    retriever = Retriever(
        index_path="data/processed/scraped_catalog.index",
        metadata_path="data/processed/scraped_embeddings_metadata.json",
        default_top_k=1  # Only need top result
    )
    
    query_builder = QueryBuilder()
    
    predictions = []
    
    for idx, row in test_df.iterrows():
        query_text = row.get('query', '')
        
        if not query_text:
            logger.warning(f"Skipping row {idx}: empty query")
            predictions.append({
                'query': '',
                'assessment_url': ''
            })
            continue
        
        try:
            # Build query
            query_dict = {'job_role': query_text}
            query_str = query_builder.build_query_text(query_dict)
            
            # Retrieve top result
            search_results = retriever.search(query_str, top_k=1)
            
            if search_results and len(search_results) > 0:
                top_result = search_results[0]
                assessment_url = top_result.get('url', '')
                assessment_name = top_result.get('assessment_name', 'Unknown')
                
                predictions.append({
                    'query': query_text,
                    'assessment_url': assessment_url
                })
                
                logger.info(f"Query {idx+1}: '{query_text[:50]}...' → {assessment_name}")
            else:
                logger.warning(f"No results for query {idx+1}: '{query_text[:50]}...'")
                predictions.append({
                    'query': query_text,
                    'assessment_url': ''
                })
                
        except Exception as e:
            logger.error(f"Error processing query {idx}: {e}")
            predictions.append({
                'query': query_text,
                'assessment_url': ''
            })
    
    predictions_df = pd.DataFrame(predictions)
    logger.info(f"Generated {len(predictions_df)} predictions")
    
    return predictions_df


def save_predictions(predictions_df: pd.DataFrame, output_path: str = "predictions.csv"):
    """
    Save predictions to CSV.
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Output file path
    """
    predictions_df.to_csv(output_path, index=False)
    logger.info(f"✅ Predictions saved to: {output_path}")


def main():
    """Main execution function."""
    logger.info("=" * 70)
    logger.info("PREDICTION GENERATION - SHL RECOMMENDER")
    logger.info("=" * 70)
    
    # Check if test data exists
    test_path = Path("data/evaluation/test.csv")
    if not test_path.exists():
        logger.error(f"❌ Test data not found: {test_path}")
        logger.error("Please place test.csv in data/evaluation/")
        return
    
    # Check if scraped index exists
    index_path = Path("data/processed/scraped_catalog.index")
    if not index_path.exists():
        logger.error(f"❌ Scraped index not found: {index_path}")
        logger.error("Please run: python scripts/build_index_from_scraped.py")
        return
    
    # Load test data
    test_df = load_test_data(str(test_path))
    
    # Generate predictions
    predictions_df = generate_predictions(test_df)
    
    # Save predictions
    save_predictions(predictions_df, output_path="predictions.csv")
    
    # Summary
    print("\n" + "=" * 70)
    print("✅ PREDICTIONS GENERATED")
    print("=" * 70)
    print(f"Total predictions: {len(predictions_df)}")
    print(f"Output file: predictions.csv")
    print("=" * 70)
    print("\n📋 Sample predictions:")
    print(predictions_df.head(5).to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
