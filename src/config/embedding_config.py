"""
Embedding Configuration

Responsibility:
- Centralize all embedding-related configuration
- Provide environment variable overrides
- Document model choices and vector database decisions
- No executable logic - config only

Design Decisions:
- Using environment variables for flexibility across environments
- Sensible defaults for local development
- Clear documentation of WHY each choice was made
"""

import os

# =============================================================================
# EMBEDDING MODEL CONFIGURATION
# =============================================================================

# Model choice: sentence-transformers/all-MiniLM-L6-v2
#
# WHY this model:
# - Fast inference (384-dimensional embeddings)
# - Good quality for semantic search
# - Widely used and well-documented
# - Works offline (no API calls needed)
# - Free and open-source
# - Optimized for sentence/paragraph similarity
#
# Alternatives considered:
# - OpenAI ada-002: Requires API key, costs money, external dependency
# - all-mpnet-base-v2: Higher quality but slower (768 dims)
# - BGE models: Good but less established/documented
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Vector dimension for the chosen model
#
# WHY 384:
# - all-MiniLM-L6-v2 outputs 384-dimensional vectors
# - Good balance between quality and performance
# - Smaller than 768 (faster FAISS operations)
# - Larger than 128 (better semantic capture)
#
# Set to None if using a model with dynamic dimensions
VECTOR_DIMENSION = int(os.getenv("VECTOR_DIMENSION", "384"))

# Batch size for embedding generation
#
# WHY 32:
# - Efficient GPU/CPU utilization without memory issues
# - sentence-transformers default recommendation
# - Works well for catalogs with 10-1000 items
# - Can be tuned based on hardware (8 for CPU, 64 for GPU)
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))


# =============================================================================
# VECTOR DATABASE CONFIGURATION
# =============================================================================

# Vector database choice: FAISS (Facebook AI Similarity Search)
#
# WHY FAISS over managed vector databases:
#
# ✅ REASONS FOR FAISS:
# 1. LOCAL & DETERMINISTIC
#    - No external service dependencies
#    - Reproducible results (critical for evaluation)
#    - Works offline (no network needed)
#    - No API rate limits or costs
#
# 2. INTERVIEW-FRIENDLY
#    - Reviewers can run the code immediately
#    - No account setup or API keys needed
#    - Easy to inspect and debug
#    - Simple file-based persistence
#
# 3. PERFORMANCE
#    - Extremely fast for < 10K vectors (our use case)
#    - Optimized C++ core with Python bindings
#    - Supports GPU acceleration if needed
#    - Sub-millisecond search times
#
# 4. SIMPLICITY
#    - Single pip install (faiss-cpu or faiss-gpu)
#    - Simple API (index.add(), index.search())
#    - No server management
#    - No infrastructure overhead
#
# ❌ REASONS AGAINST MANAGED VECTOR DBs (Pinecone, Weaviate, Qdrant):
# 1. External dependencies (requires API keys, network, accounts)
# 2. Costs money for production usage
# 3. Harder to reproduce/evaluate for reviewers
# 4. Overkill for small catalogs (< 10K items)
# 5. Adds complexity without clear benefits at this scale
#
# WHEN TO SWITCH TO MANAGED VECTOR DB:
# - Catalog grows beyond 100K items
# - Need distributed search across multiple servers
# - Require real-time updates with high concurrency
# - Need advanced filtering/metadata search
# - Moving to production with high availability requirements

# FAISS index type selection
#
# WHY IndexFlatL2 for now:
# - Exact nearest neighbor search (no approximation)
# - Perfect for < 10K vectors
# - Simple and reliable
# - Easy to understand and debug
#
# Future optimization (when catalog > 10K):
# - IndexIVFFlat: Inverted file index with clustering
# - IndexHNSW: Hierarchical Navigable Small World graphs
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "IndexFlatL2")


# =============================================================================
# PATHS CONFIGURATION
# =============================================================================

# Directory to store processed embeddings and FAISS index
EMBEDDINGS_DIR = os.getenv(
    "EMBEDDINGS_DIR",
    "data/processed"
)

# FAISS index file path
FAISS_INDEX_PATH = os.path.join(EMBEDDINGS_DIR, "catalog.index")

# Embeddings metadata file (maps index positions to catalog items)
EMBEDDINGS_METADATA_PATH = os.path.join(EMBEDDINGS_DIR, "embeddings_metadata.json")


# =============================================================================
# SIMILARITY SEARCH CONFIGURATION
# =============================================================================

# Default number of top results to return
#
# WHY 5:
# - Good balance for user experience (not too many, not too few)
# - Matches typical recommendation system defaults
# - Enough to provide options without overwhelming
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))

# Similarity threshold (0-1 for cosine, can be negative for L2)
#
# WHY None (no threshold by default):
# - Always return top K results for UX consistency
# - Let users see all recommendations with scores
# - Threshold can be applied at API layer if needed
SIMILARITY_THRESHOLD = os.getenv("SIMILARITY_THRESHOLD", None)
if SIMILARITY_THRESHOLD is not None:
    SIMILARITY_THRESHOLD = float(SIMILARITY_THRESHOLD)


# =============================================================================
# VALIDATION
# =============================================================================

# Validate critical configuration on import
if VECTOR_DIMENSION <= 0:
    raise ValueError(f"VECTOR_DIMENSION must be positive, got {VECTOR_DIMENSION}")

if BATCH_SIZE <= 0:
    raise ValueError(f"BATCH_SIZE must be positive, got {BATCH_SIZE}")

if DEFAULT_TOP_K <= 0:
    raise ValueError(f"DEFAULT_TOP_K must be positive, got {DEFAULT_TOP_K}")
