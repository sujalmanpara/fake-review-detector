# 🕵️ Fake Review Detector

ML-powered fake review detection for the Shopping Agent Marketplace. XGBoost model trained on 40K+ labeled reviews achieving **90.2% accuracy**.

## Performance

| Model | Accuracy | F1 |
|-------|----------|-----|
| RandomForest | 87.98% | — |
| GradientBoosting | 88.98% | — |
| Ensemble | 89.82% | 89.76% |
| **XGBoost** ✅ | **90.19%** | **90.19%** |

vs. previous keyword approach: ~60% accuracy

## Quick Start

```bash
cd fake-review-detector
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download dataset & train
python data/download_data.py
python train_fast.py

# Run API
uvicorn app:app --host 0.0.0.0 --port 8100
```

## API Endpoints

### `POST /detect` — Single review
```json
{"review_text": "Amazing product!!! Best ever!!!", "rating": 5}
→ {"is_fake": true, "confidence": 0.87, "risk_level": "high", "reasons": ["Excessive exclamation marks", "Extreme positive sentiment"]}
```

### `POST /detect/batch` — Batch (up to 100)
```json
{"reviews": [{"review_text": "...", "rating": 5}, ...]}
→ {"results": [...], "summary": {"total": 10, "fake_count": 3, "fake_percentage": 30.0}}
```

### `GET /health`
```json
{"status": "ok", "model_version": "1.0", "model_type": "XGBClassifier", "accuracy": 0.9019}
```

## Integration with Shopping Agent

Replace `analyzers.py` in your agent with `integration/analyzers_ml.py`:

```python
# In executor.py, change:
from .analyzers import analyze_fake_reviews
# To:
from .analyzers_ml import analyze_fake_reviews
```

Same function signature — drop-in replacement. Falls back to keyword detection if model files are missing.

## Features Used (16 linguistic + 200 TF-IDF)

- Review length, word count, avg word length
- Sentiment score & subjectivity (TextBlob)
- Exclamation/caps/question mark ratios
- First-person pronoun density
- POS tag ratios (adjectives, adverbs, nouns)
- Unique word ratio, readability score
- Average sentence length, digit ratio
- Top 200 TF-IDF n-grams (1-3 grams)

## Dataset

40K labeled reviews from HuggingFace (`theArijitDas/Fake-Reviews-Dataset`), balanced 50/50 fake/real.
