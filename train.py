"""Train fake review detection models."""
import os
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import issparse, hstack, csr_matrix
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from xgboost import XGBClassifier
import joblib

from features import build_feature_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_reviews.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_data():
    print("[*] Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"[+] Loaded {len(df)} reviews. Distribution:")
    print(df["label"].value_counts().to_string())
    return np.array(df["text"].tolist()), np.array(df["label"].tolist())


def train_model(X_train_feat, y_train, X_test_feat, y_test):
    """Train RandomForest and XGBoost, return best."""

    # Convert sparse matrices to dense for RandomForest
    if issparse(X_train_feat):
        X_train_dense = X_train_feat.toarray()
        X_test_dense = X_test_feat.toarray()
    else:
        X_train_dense = np.array(X_train_feat)
        X_test_dense = np.array(X_test_feat)

    results = {}

    # --- RandomForest ---
    print("\n[*] Training RandomForest with hyperparameter tuning...")
    rf_params = {
        "n_estimators": [300, 500],
        "max_depth": [30, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", None],
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=1)
    rf_search = RandomizedSearchCV(
        rf, rf_params, n_iter=10, cv=3, scoring="accuracy",
        random_state=42, n_jobs=1, verbose=1
    )
    t0 = time.time()
    rf_search.fit(X_train_dense, y_train)
    rf_time = time.time() - t0

    rf_pred = rf_search.best_estimator_.predict(X_test_dense)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)

    print(f"\n[+] RandomForest — Accuracy: {rf_acc:.4f}, F1: {rf_f1:.4f} (trained in {rf_time:.1f}s)")
    print(f"    Best params: {rf_search.best_params_}")
    print(classification_report(y_test, rf_pred, target_names=["Real", "Fake"]))
    results["rf"] = {"model": rf_search.best_estimator_, "acc": rf_acc, "f1": rf_f1}

    # --- XGBoost ---
    print("[*] Training XGBoost with hyperparameter tuning...")
    xgb_params = {
        "n_estimators": [300, 500],
        "max_depth": [7, 10, 15],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.8, 0.9],
        "reg_alpha": [0, 0.1],
        "reg_lambda": [1, 1.5],
    }
    xgb = XGBClassifier(random_state=42, n_jobs=1, eval_metric="logloss")
    xgb_search = RandomizedSearchCV(
        xgb, xgb_params, n_iter=10, cv=3, scoring="accuracy",
        random_state=42, n_jobs=1, verbose=1
    )
    t0 = time.time()
    xgb_search.fit(X_train_dense, y_train)
    xgb_time = time.time() - t0

    xgb_pred = xgb_search.best_estimator_.predict(X_test_dense)
    xgb_acc = accuracy_score(y_test, xgb_pred)
    xgb_f1 = f1_score(y_test, xgb_pred)

    print(f"\n[+] XGBoost — Accuracy: {xgb_acc:.4f}, F1: {xgb_f1:.4f} (trained in {xgb_time:.1f}s)")
    print(f"    Best params: {xgb_search.best_params_}")
    print(classification_report(y_test, xgb_pred, target_names=["Real", "Fake"]))
    results["xgb"] = {"model": xgb_search.best_estimator_, "acc": xgb_acc, "f1": xgb_f1}

    # Pick best
    best_key = max(results, key=lambda k: results[k]["acc"])
    print(f"\n[★] Best model: {'RandomForest' if best_key == 'rf' else 'XGBoost'} with accuracy {results[best_key]['acc']:.4f}")

    return results[best_key]["model"], results


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load data
    X_text, y = load_data()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[*] Split: {len(X_train)} train, {len(X_test)} test")

    # Build and fit feature pipeline
    print("[*] Building feature pipeline...")
    feature_pipeline = build_feature_pipeline()
    print("[*] Fitting feature pipeline on training data...")
    X_train_feat = feature_pipeline.fit_transform(X_train)
    X_test_feat = feature_pipeline.transform(X_test)

    print(f"[+] Feature matrix shape: {X_train_feat.shape if hasattr(X_train_feat, 'shape') else 'unknown'}")

    # Train
    best_model, all_results = train_model(X_train_feat, y_train, X_test_feat, y_test)

    # Save
    model_path = os.path.join(MODELS_DIR, "fake_review_model.joblib")
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")

    joblib.dump(best_model, model_path)
    joblib.dump(feature_pipeline, pipeline_path)

    metrics = {
        "model_type": type(best_model).__name__,
        "version": "1.0",
        "results": {
            name: {"accuracy": r["acc"], "f1": r["f1"]}
            for name, r in all_results.items()
        },
        "best_accuracy": max(r["acc"] for r in all_results.values()),
        "best_f1": max(r["f1"] for r in all_results.values()),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "feature_count": X_train_feat.shape[1] if hasattr(X_train_feat, "shape") else "unknown",
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[+] Model saved: {model_path}")
    print(f"[+] Pipeline saved: {pipeline_path}")
    print(f"[+] Metrics saved: {metrics_path}")
    print(f"\n{'='*50}")
    print(f"  BEST ACCURACY: {metrics['best_accuracy']:.4f}")
    print(f"  BEST F1 SCORE: {metrics['best_f1']:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
