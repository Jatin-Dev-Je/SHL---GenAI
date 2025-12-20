# Evaluation & Prediction Workflow

## 📋 Prerequisites

Before running evaluation and predictions, you need:

1. **Scraped FAISS Index** - Run this first:
   ```bash
   python scripts/build_index_from_scraped.py
   ```
   This creates:
   - `data/processed/scraped_catalog.index`
   - `data/processed/scraped_embeddings_metadata.json`

2. **Evaluation Datasets** - Place your provided datasets:
   - `data/evaluation/train.csv` (with columns: query, correct_assessment_url)
   - `data/evaluation/test.csv` (with column: query)

   Example formats are in:
   - `data/evaluation/train_EXAMPLE.csv`
   - `data/evaluation/test_EXAMPLE.csv`

## 🧪 Phase 6: Evaluate Recall@10

Once you have the datasets in place:

```bash
python scripts/evaluate_recall.py
```

**What it does:**
- Loads training data with labeled query-assessment pairs
- Retrieves top 10 results for each query
- Checks if correct URL appears in top 10
- Computes Mean Recall@10
- Saves detailed results to `data/evaluation/recall_results.csv`

**Expected output:**
```
📊 FINAL METRIC (FOR README)
======================================================================
Mean Recall@10: 0.XXXX
Percentage: XX.XX%
======================================================================
```

**Save this value** - you'll add it to your README.

## 📝 Phase 7: Generate Predictions

```bash
python scripts/generate_predictions.py
```

**What it does:**
- Loads test queries
- Runs recommendation for each query
- Selects top-ranked assessment
- Outputs `predictions.csv` with columns: query, assessment_url

**Output file:** `predictions.csv` (mandatory for submission)

## ✅ Verification Checklist

Before proceeding to final documentation:

- [ ] `build_index_from_scraped.py` executed successfully
- [ ] `data/processed/scraped_catalog.index` exists (20 assessments)
- [ ] `train.csv` and `test.csv` placed in `data/evaluation/`
- [ ] `evaluate_recall.py` executed, Recall@10 recorded
- [ ] `predictions.csv` generated in project root
- [ ] Original `catalog.index` still intact (3 assessments)

## 🚀 Next Steps

After completing evaluation and predictions:

1. Update main README.md with:
   - Recall@10 metric
   - Scraping explanation
   - Complete architecture

2. Create 2-page approach document

3. Final commit and push to GitHub
