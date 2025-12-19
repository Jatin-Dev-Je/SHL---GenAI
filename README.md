# SHL GenAI Recommender

**Production-ready AI-powered recommendation system for SHL assessments** using RAG (Retrieval-Augmented Generation), FAISS vector search, and sentence transformers.

## 🎯 What It Does

Given a **job requirement or description**, the system recommends the **best SHL assessment products** based on semantic similarity.

### Example

**Input:** *"I need leadership assessment tools for senior managers with team responsibilities"*

**Output:**
```json
{
  "recommendations": [
    {
      "product_name": "Team Leadership Competency Profile",
      "similarity_score": 0.92,
      "category": "Leadership"
    },
    ...
  ]
}
```

## 🔄 How It Works

```
User Query (job description)
        ↓
Text Cleaning & Normalization
        ↓
Sentence Transformer (384-dim vector)
        ↓
FAISS Similarity Search (Inner Product)
        ↓
Top-N SHL Products with Scores
```

## 📁 Project Structure (Production-Ready)

```
shl-genai-recommender/
│
├── app/                          # Application source code
│   │
│   ├── main.py                   # FastAPI entry point
│   │
│   ├── api/                      # HTTP layer (API endpoints only)
│   │   ├── __init__.py
│   │   └── recommendations.py    # /api/recommend endpoint
│   │
│   ├── core/                     # App-wide utilities
│   │   ├── __init__.py
│   │   ├── config.py             # Settings & environment variables
│   │   └── logging.py            # Logging configuration
│   │
│   ├── services/                 # Business logic (NO FastAPI here)
│   │   ├── __init__.py
│   │   ├── catalog_loader.py     # Load SHL catalog from CSV
│   │   ├── embedding_service.py  # Text → vector embeddings
│   │   ├── vector_store.py       # FAISS index management
│   │   └── recommender.py        # Recommendation orchestration
│   │
│   ├── models/                   # Data contracts (Pydantic)
│   │   ├── __init__.py
│   │   ├── request.py            # API request schemas
│   │   └── response.py           # API response schemas
│   │
│   └── utils/                    # Helper utilities
│       ├── __init__.py
│       └── text_cleaner.py       # Text preprocessing
│
├── data/                         # Data files
│   ├── raw/
│   │   └── shl_catalog.csv       # Raw SHL product catalog
│   │
│   └── processed/
│       ├── catalog_embeddings.npy # Pre-computed embeddings
│       └── faiss.index            # FAISS vector index
│
├── scripts/                      # One-time / manual scripts
│   └── build_index.py            # Build FAISS index offline + generate sample data
│
├── tests/                        # Automated tests
│   ├── __init__.py
│   ├── test_recommender.py       # Service tests
│   └── test_api.py               # API endpoint tests
│
├── notebooks/                    # Optional analysis
│   └── exploration.ipynb
│
├── .env                          # Environment variables
├── .gitignore
├── requirements.txt
├── README.md
└── run.bat                       # Windows startup script
```

## 🚀 Quick Start

### 1. Clone & Setup

```powershell
# Navigate to project
cd D:\shl-genai-recommender

# Create virtual environment (if not exists)
python -m venv venv

# Activate environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Build FAISS Index (Offline)

```powershell
python scripts\build_index.py
```

**This script will:**
- Auto-generate sample catalog if not exists
- Generate embeddings for all products
- Create and save FAISS index

**Why offline?** 
- Embedding generation is expensive
- Index is reused across API requests
- Production best practice

### 3. Start the API

**Option A: Direct**
```powershell
python app\main.py
```

**Option B: Using run script**
```powershell
run.bat
```

The API will be available at:
- **Base:** `http://localhost:8000`
- **Swagger Docs:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

## 📡 API Usage

### Get Recommendations

```bash
POST /api/recommend
```

**Request:**
```json
{
  "query": "Leadership assessment for managers with team responsibilities",
  "top_k": 5
}
```

**Response:**
```json
{
  "query": "Leadership assessment for managers...",
  "recommendations": [
    {
      "product_id": "TLCP",
      "product_name": "Team Leadership Competency Profile",
      "description": "Assessment of leadership competencies for team leaders",
      "category": "Leadership",
      "target_audience": "Managers",
      "similarity_score": 0.92
    }
  ],
  "count": 5
}
```

### Rebuild Index

```bash
POST /api/rebuild-index
```

Use this after updating `data/raw/shl_catalog.csv`.

### Index Statistics

```bash
GET /api/index-stats
```

Returns current index size and embedding details.

## 🧪 Testing

```powershell
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html

# Run specific test file
pytest tests/test_recommender.py -v
```

## ⚙️ Configuration

Edit `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `APP_NAME` | Application name | SHL GenAI Recommender |
| `DEBUG` | Debug mode | True |
| `CATALOG_PATH` | Catalog CSV path | data/raw/shl_catalog.csv |
| `FAISS_INDEX_PATH` | FAISS index path | data/processed/faiss.index |
| `EMBEDDING_MODEL` | Sentence transformer model | all-MiniLM-L6-v2 |
| `EMBEDDING_DIMENSION` | Vector dimension | 384 |
| `TOP_K_RESULTS` | Default recommendations | 5 |
| `API_PORT` | API server port | 8000 |

## 🏗️ Architecture Highlights

### ✅ Clean Separation of Concerns

- **`api/`** → HTTP only (FastAPI routes)
- **`services/`** → Pure business logic (testable, reusable)
- **`models/`** → Clear request/response contracts
- **`utils/`** → Shared utilities

### ✅ Production Best Practices

1. **Offline Index Building** - Embeddings pre-computed
2. **FAISS Optimization** - Uses inner product for normalized vectors
3. **Stateless Services** - Easy to scale horizontally
4. **Environment-based Config** - `.env` for different environments
5. **Comprehensive Logging** - Structured logs for debugging

### ✅ Scalability Considerations

- For **<10K products**: Uses `IndexFlatIP` (exact search)
- For **>10K products**: Switches to `IndexIVFFlat` (clustering)
- GPU support available via FAISS GPU index

## 📊 Tech Stack

- **Framework:** FastAPI
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Search:** FAISS (Facebook AI Similarity Search)
- **Data Processing:** Pandas, NumPy
- **Validation:** Pydantic
- **Testing:** Pytest

## 🎓 Why This Structure?

**For SHL Reviewers:**
1. Clear separation → easy to understand
2. Scripts folder → see offline processing
3. data/raw vs processed → explicit pipeline
4. Services layer → testable without API

**For Production:**
1. Stateless design → horizontal scaling
2. Offline indexing → fast API responses
3. Environment config → multi-environment deployment
4. Comprehensive logging → debugging in production

## 📝 Development Workflow

```powershell
# 1. Update catalog
pythoBuild index (auto-generates catalog if needed)
python scripts\build_index.py

# 2. Run tests
pytest tests/ -v

# 3hon app\main.py
```

## 🐛 Troubleshooting

**Q: Index not found error**
```
A: Run: python scripts\build_index.py
```

**Q: Catalog not found**
   (This will auto-generate catalog and build index)
```

**Q: Want to use custom catalog**
```
A: Place your CSV at data/raw/shl_catalog.csv
   Then run: python scripts\build_index
```
A: Use GPU-enabled sentence-transformers or smaller model
```

## 📄 License

MIT License

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Run linting: `black app/ tests/`
5. Submit pull request

---

**Built with ❤️ for SHL Assessment Recommendations**
