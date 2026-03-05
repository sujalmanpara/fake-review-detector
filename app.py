"""FastAPI application for fake review detection."""
import os
import json
import numpy as np
from scipy.sparse import issparse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib

from features import extract_reasons

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Load model and pipeline at startup ---
model = None
feature_pipeline = None
metrics = {}

def load_models():
    global model, feature_pipeline, metrics
    model_path = os.path.join(MODELS_DIR, "fake_review_model.joblib")
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")

    if not os.path.exists(model_path):
        raise RuntimeError(f"Model not found at {model_path}. Run train.py first.")

    model = joblib.load(model_path)
    feature_pipeline = joblib.load(pipeline_path)

    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

load_models()

# --- App ---
app = FastAPI(
    title="Fake Review Detector",
    description="ML-powered fake review detection API for marketplace agents",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Models ---
class ReviewInput(BaseModel):
    review_text: str = Field(..., min_length=1, description="The review text to analyze")
    rating: int | None = Field(None, ge=1, le=5, description="Star rating (1-5)")

class ReviewResult(BaseModel):
    is_fake: bool
    confidence: float
    risk_level: str
    reasons: list[str]

class BatchInput(BaseModel):
    reviews: list[ReviewInput]

class BatchSummary(BaseModel):
    total: int
    fake_count: int
    real_count: int
    fake_percentage: float

class BatchResult(BaseModel):
    results: list[ReviewResult]
    summary: BatchSummary

class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_type: str
    accuracy: float
    f1_score: float


# --- Helpers ---
def predict_single(review_text: str, rating: int | None = None) -> ReviewResult:
    """Run prediction on a single review."""
    X = np.array([review_text])
    X_feat = feature_pipeline.transform(X)

    if issparse(X_feat):
        X_feat = X_feat.toarray()

    proba = model.predict_proba(X_feat)[0]
    fake_prob = proba[1]  # probability of class 1 (fake)

    is_fake = fake_prob >= 0.5
    confidence = round(float(fake_prob if is_fake else 1 - fake_prob), 4)

    if fake_prob >= 0.8:
        risk_level = "high"
    elif fake_prob >= 0.5:
        risk_level = "medium"
    else:
        risk_level = "low"

    reasons = extract_reasons(review_text, rating)

    return ReviewResult(
        is_fake=is_fake,
        confidence=confidence,
        risk_level=risk_level,
        reasons=reasons,
    )


# --- Endpoints ---
@app.post("/detect", response_model=ReviewResult)
async def detect_review(review: ReviewInput):
    """Detect if a single review is fake."""
    try:
        return predict_single(review.review_text, review.rating)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/batch", response_model=BatchResult)
async def detect_batch(batch: BatchInput):
    """Detect fake reviews in a batch."""
    if len(batch.reviews) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 reviews per batch")

    try:
        results = [predict_single(r.review_text, r.rating) for r in batch.reviews]
        fake_count = sum(1 for r in results if r.is_fake)
        return BatchResult(
            results=results,
            summary=BatchSummary(
                total=len(results),
                fake_count=fake_count,
                real_count=len(results) - fake_count,
                fake_percentage=round(fake_count / len(results) * 100, 1) if results else 0,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check with model info."""
    return HealthResponse(
        status="ok",
        model_version=metrics.get("version", "unknown"),
        model_type=metrics.get("model_type", "unknown"),
        accuracy=metrics.get("best_accuracy", 0),
        f1_score=metrics.get("best_f1", 0),
    )
