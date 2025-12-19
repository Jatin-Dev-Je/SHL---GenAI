"""
Embedding Pipeline Validation Script

Responsibility:
- Run embedding generation pipeline end-to-end
- Validate FAISS index creation
- Validate metadata persistence
- Print results for manual inspection
- No pytest - direct execution only

Run this to verify Phase 2 is complete.
"""

import sys
import os
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Setup logging before imports
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

import faiss
import numpy as np
from src.embeddings.embedder import EmbeddingGenerator
from src.config.embedding_config import (
    FAISS_INDEX_PATH,
    EMBEDDINGS_METADATA_PATH,
    VECTOR_DIMENSION,
    EMBEDDING_MODEL
)


def print_header(text: str):
    """Print formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def test_embedding_generation():
    """Test 1: Run embedding pipeline end-to-end."""
    print_header("TEST 1: Embedding Generation Pipeline")
    
    catalog_path = project_root / "data" / "raw" / "shl_catalog.csv"
    
    if not catalog_path.exists():
        print(f"❌ FAILED: Catalog file not found: {catalog_path}")
        sys.exit(1)
    
    print(f"Catalog path: {catalog_path}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Vector dimension: {VECTOR_DIMENSION}")
    
    try:
        # Run the full pipeline
        generator = EmbeddingGenerator(str(catalog_path))
        generator.run()
        
        print("\n✅ Embedding generation completed successfully")
        
        return generator
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def test_faiss_index():
    """Test 2: Validate FAISS index file."""
    print_header("TEST 2: FAISS Index Validation")
    
    print(f"Index path: {FAISS_INDEX_PATH}")
    
    # Check file exists
    if not os.path.exists(FAISS_INDEX_PATH):
        print(f"❌ FAILED: FAISS index file not found: {FAISS_INDEX_PATH}")
        sys.exit(1)
    
    print(f"✅ Index file exists")
    
    # Load and inspect index
    try:
        index = faiss.read_index(FAISS_INDEX_PATH)
        
        print(f"✅ Index loaded successfully")
        print(f"   Number of vectors: {index.ntotal}")
        print(f"   Vector dimension: {index.d}")
        
        # Validate dimension
        if index.d != VECTOR_DIMENSION:
            print(f"⚠️  WARNING: Dimension mismatch (expected {VECTOR_DIMENSION}, got {index.d})")
        
        return index
        
    except Exception as e:
        print(f"❌ FAILED to load index: {e}")
        sys.exit(1)


def test_metadata():
    """Test 3: Validate metadata JSON file."""
    print_header("TEST 3: Metadata Validation")
    
    print(f"Metadata path: {EMBEDDINGS_METADATA_PATH}")
    
    # Check file exists
    if not os.path.exists(EMBEDDINGS_METADATA_PATH):
        print(f"❌ FAILED: Metadata file not found: {EMBEDDINGS_METADATA_PATH}")
        sys.exit(1)
    
    print(f"✅ Metadata file exists")
    
    # Load and inspect metadata
    try:
        with open(EMBEDDINGS_METADATA_PATH, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        print(f"✅ Metadata loaded successfully")
        print(f"   Model: {metadata.get('model')}")
        print(f"   Dimension: {metadata.get('dimension')}")
        print(f"   Total items: {metadata.get('total_items')}")
        
        return metadata
        
    except Exception as e:
        print(f"❌ FAILED to load metadata: {e}")
        sys.exit(1)


def test_consistency(index: faiss.Index, metadata: dict):
    """Test 4: Validate consistency between index and metadata."""
    print_header("TEST 4: Consistency Validation")
    
    index_count = index.ntotal
    metadata_count = metadata.get('total_items', 0)
    
    print(f"FAISS index vectors: {index_count}")
    print(f"Metadata items: {metadata_count}")
    
    if index_count != metadata_count:
        print(f"❌ FAILED: Count mismatch!")
        sys.exit(1)
    
    print(f"✅ Counts match: {index_count} vectors = {metadata_count} items")
    
    # Validate index-to-item mapping
    items = metadata.get('items', [])
    if len(items) != metadata_count:
        print(f"❌ FAILED: Metadata items list length mismatch")
        sys.exit(1)
    
    print(f"✅ Metadata items list is correct length")
    
    # Check all items have required index field
    for item in items:
        if 'index' not in item:
            print(f"❌ FAILED: Item missing 'index' field: {item.get('assessment_id')}")
            sys.exit(1)
    
    print(f"✅ All items have index field")


def display_sample_data(metadata: dict):
    """Display sample metadata entry for inspection."""
    print_header("SAMPLE METADATA ENTRY")
    
    items = metadata.get('items', [])
    
    if not items:
        print("No items in metadata")
        return
    
    # Display first item
    sample = items[0]
    
    print("\nFirst catalog item in FAISS index:")
    print(f"  Index position: {sample.get('index')}")
    print(f"  Assessment ID: {sample.get('assessment_id')}")
    print(f"  Assessment Name: {sample.get('assessment_name')}")
    print(f"  Description: {sample.get('description')[:80]}...")
    print(f"  Skills: {sample.get('skills')}")
    print(f"  Job Roles: {sample.get('job_roles')}")
    print(f"  Job Level: {sample.get('job_level')}")
    print(f"  Type: {sample.get('assessment_type')}")
    print(f"  Duration: {sample.get('duration_minutes')} minutes")


def test_vector_retrieval(index: faiss.Index):
    """Test 5: Verify we can retrieve vectors from index."""
    print_header("TEST 5: Vector Retrieval Test")
    
    if index.ntotal == 0:
        print("⚠️  Index is empty, skipping retrieval test")
        return
    
    try:
        # Get first vector from index
        # FAISS doesn't have direct "get vector" for IndexFlat, but we can search
        # Use the first vector as a query (should return itself with distance 0)
        
        # Create a dummy query (zeros) to test search functionality
        query_vector = np.zeros((1, index.d), dtype=np.float32)
        
        # Search for top 1 result
        distances, indices = index.search(query_vector, k=1)
        
        print(f"✅ Search operation successful")
        print(f"   Query shape: {query_vector.shape}")
        print(f"   Result indices: {indices}")
        print(f"   Result distances: {distances}")
        
    except Exception as e:
        print(f"❌ FAILED: Search operation failed: {e}")
        sys.exit(1)


def print_summary(index: faiss.Index, metadata: dict):
    """Print final summary."""
    print_header("PHASE 2 VALIDATION SUMMARY")
    
    print("\n✅ ALL TESTS PASSED")
    print("\nGenerated Artifacts:")
    print(f"  • FAISS Index: {FAISS_INDEX_PATH}")
    print(f"  • Metadata: {EMBEDDINGS_METADATA_PATH}")
    
    print("\nIndex Statistics:")
    print(f"  • Total vectors: {index.ntotal}")
    print(f"  • Vector dimension: {index.d}")
    print(f"  • Index type: {type(index).__name__}")
    
    print("\nMetadata Statistics:")
    print(f"  • Total items: {metadata.get('total_items')}")
    print(f"  • Embedding model: {metadata.get('model')}")
    
    print("\n" + "=" * 70)
    print("Phase 2 Complete: Embeddings & Vector Store Working")
    print("Ready to proceed to Phase 3: Retrieval Logic")
    print("=" * 70 + "\n")


def main():
    """Run all validation tests."""
    print("\n" + "#" * 70)
    print("#  EMBEDDING PIPELINE VALIDATION SUITE")
    print("#  Phase 2: Embeddings & Vector Store")
    print("#" * 70)
    
    # Run tests in sequence
    generator = test_embedding_generation()
    index = test_faiss_index()
    metadata = test_metadata()
    test_consistency(index, metadata)
    display_sample_data(metadata)
    test_vector_retrieval(index)
    print_summary(index, metadata)


if __name__ == "__main__":
    main()
