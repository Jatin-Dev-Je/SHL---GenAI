"""
Evaluate Recall@10 for the recommendation system.

This script:
- Loads labeled training data (query, correct_assessment_url)
- Runs retrieval pipeline using scraped FAISS index
- Retrieves top 10 results per query
- Checks if correct URL appears in top 10
- Computes Mean Recall@10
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


def load_train_data(train_path: str = "data/evaluation/train.csv") -> pd.DataFrame:
    """
    Load training data with labeled query-assessment pairs.
    
    Args:
        train_path: Path to training CSV
        
    Returns:
        DataFrame with queries and correct URLs
    """
    logger.info(f"Loading training data from: {train_path}")
    df = pd.read_csv(train_path)
    logger.info(f"Loaded {len(df)} labeled query-assessment pairs")
    return df


def evaluate_recall_at_k(train_df: pd.DataFrame, k: int = 10) -> dict:
    """
    Evaluate Recall@K for the retrieval system.
    
    Args:
        train_df: DataFrame with columns [query, correct_assessment_url]
        k: Number of top results to consider (default: 10)
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("=" * 70)
    logger.info(f"EVALUATING RECALL@{k}")
    logger.info("=" * 70)
    
    # Initialize retriever with scraped index
    retriever = Retriever(
        index_path="data/processed/scraped_catalog.index",
        metadata_path="data/processed/scraped_embeddings_metadata.json",
        default_top_k=k
    )
    
    query_builder = QueryBuilder()
    
    hits = 0
    total = len(train_df)
    results = []
    
    for idx, row in train_df.iterrows():
        query_text = row.get('query', '')
        correct_url = row.get('correct_assessment_url', '').strip().lower()
        
        if not query_text or not correct_url:
            logger.warning(f"Skipping row {idx}: missing query or URL")
            continue
        
        try:
            # Build query (if structured fields available, parse them)
            # For now, assume query is free text
            query_dict = {'job_role': query_text}
            query_str = query_builder.build_query_text(query_dict)
            
            # Retrieve top-k results
            search_results = retriever.search(query_str, top_k=k)
            
            # Check if correct URL is in top-k
            retrieved_urls = [r['url'].strip().lower() for r in search_results if 'url' in r]
            
            is_hit = correct_url in retrieved_urls
            if is_hit:
                hits += 1
            
            results.append({
                'query': query_text,
                'correct_url': correct_url,
                'hit': is_hit,
                'top_result': search_results[0]['assessment_name'] if search_results else 'N/A'
            })
            
            # Log per-query result
            status = "✅ HIT" if is_hit else "❌ MISS"
            logger.info(f"Query {idx+1}/{total}: {status} - '{query_text[:50]}...'")
            
        except Exception as e:
            logger.error(f"Error processing query {idx}: {e}")
            results.append({
                'query': query_text,
                'correct_url': correct_url,
                'hit': False,
                'error': str(e)
            })
    
    # Compute metrics
    recall_at_k = hits / total if total > 0 else 0
    
    logger.info("=" * 70)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 70)
    logger.info(f"Total queries: {total}")
    logger.info(f"Hits (correct in top-{k}): {hits}")
    logger.info(f"Misses: {total - hits}")
    logger.info(f"📊 Recall@{k}: {recall_at_k:.4f} ({recall_at_k*100:.2f}%)")
    logger.info("=" * 70)
    
    return {
        'recall_at_k': recall_at_k,
        'k': k,
        'total_queries': total,
        'hits': hits,
        'misses': total - hits,
        'results': results
    }


def save_detailed_results(metrics: dict, output_path: str = "data/evaluation/recall_results.csv"):
    """
    Save detailed per-query results to CSV.
    
    Args:
        metrics: Dictionary with evaluation results
        output_path: Path to save results CSV
    """
    results_df = pd.DataFrame(metrics['results'])
    results_df.to_csv(output_path, index=False)
    logger.info(f"Detailed results saved to: {output_path}")


def main():
    """Main execution function."""
    logger.info("=" * 70)
    logger.info("RECALL@10 EVALUATION - SHL RECOMMENDER")
    logger.info("=" * 70)
    
    # Check if train data exists
    train_path = Path("data/evaluation/train.csv")
    if not train_path.exists():
        logger.error(f"❌ Training data not found: {train_path}")
        logger.error("Please place train.csv in data/evaluation/")
        return
    
    # Check if scraped index exists
    index_path = Path("data/processed/scraped_catalog.index")
    if not index_path.exists():
        logger.error(f"❌ Scraped index not found: {index_path}")
        logger.error("Please run: python scripts/build_index_from_scraped.py")
        return
    
    # Load training data
    train_df = load_train_data(str(train_path))
    
    # Evaluate Recall@10
    metrics = evaluate_recall_at_k(train_df, k=10)
    
    # Save detailed results
    save_detailed_results(metrics)
    
    # Print final summary
    print("\n" + "=" * 70)
    print("📊 FINAL METRIC (FOR README)")
    print("=" * 70)
    print(f"Mean Recall@10: {metrics['recall_at_k']:.4f}")
    print(f"Percentage: {metrics['recall_at_k']*100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
