# Fake Review Detection - ML Model + FastAPI

## Goal
Build a production-ready fake review detection system using RandomForest ML model with 90%+ accuracy, deployable as a FastAPI endpoint.

## What to Build

### 1. Dataset Pipeline (`data/`)
- Download and merge these datasets:
  - Kaggle Fake Reviews Dataset (~40K labeled reviews, CG=fake, OR=real) - use the HuggingFace version: `theArijitDas/Fake-Reviews-Dataset`
  - If HuggingFace download fails, generate a synthetic labeled dataset of at least 10K reviews for training
- Clean and preprocess: remove nulls, normalize text, balance classes
- Save processed dataset as `data/processed_reviews.csv`

### 2. Feature Engineering (`features.py`)
Extract these features from review text:
- **review_length**: character count
- **word_count**: word count
- **avg_word_length**: average word length
- **sentiment_score**: using TextBlob or VADER polarity
- **sentiment_subjectivity**: TextBlob subjectivity
- **exclamation_ratio**: exclamation marks / total chars
- **caps_ratio**: uppercase chars / total chars
- **first_person_ratio**: (I, my, me, mine, myself) / word count
- **adjective_ratio**: POS tag adjectives / word count
- **adverb_ratio**: POS tag adverbs / word count
- **noun_ratio**: POS tag nouns / word count
- **unique_word_ratio**: unique words / total words
- **readability_score**: Flesch reading ease (use textstat library)
- **avg_sentence_length**: words per sentence
- **tfidf_top_features**: Top 50 TF-IDF features (sparse matrix)

### 3. Model Training (`train.py`)
- Split: 80/20 train/test
- Train RandomForest with hyperparameter tuning (GridSearchCV or RandomizedSearchCV)
- Also train XGBoost for comparison
- Target: 90%+ accuracy on test set
- Save best model as `models/fake_review_model.joblib`
- Save feature pipeline as `models/feature_pipeline.joblib`
- Print classification report (precision, recall, F1, accuracy)
- Save metrics to `models/metrics.json`

### 4. FastAPI App (`app.py`)
Endpoints needed:

POST /detect
Body: {"review_text": "This product is amazing...", "rating": 5}
Response: {"is_fake": true/false, "confidence": 0.92, "risk_level": "high/medium/low", "reasons": ["Extreme sentiment", "High exclamation ratio"]}

POST /detect/batch
Body: {"reviews": [{"review_text": "...", "rating": 5}, ...]}
Response: {"results": [...], "summary": {"total": 10, "fake_count": 3, "fake_percentage": 30}}

GET /health
Response: {"status": "ok", "model_version": "1.0", "accuracy": 0.91}

### 5. Requirements (`requirements.txt`)
fastapi, uvicorn, scikit-learn, xgboost, pandas, numpy, nltk, textblob, textstat, joblib, pydantic

### 6. README.md with setup instructions, API docs, model metrics

## Important Notes
- Use joblib for model serialization
- Make feature extraction a sklearn Pipeline/Transformer for clean integration
- Add proper error handling in FastAPI
- Include CORS middleware
- Model should load once at startup, not per-request
- All Python, no notebooks
- Make it production-ready, not a prototype
