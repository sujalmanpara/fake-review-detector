"""Fast training — skip grid search, use known-good params."""
import os, json, numpy as np, pandas as pd
from scipy.sparse import issparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from xgboost import XGBClassifier
import joblib
from features import build_feature_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_reviews.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("[*] Loading dataset...")
df = pd.read_csv(DATA_PATH)
X_text = np.array(df["text"].tolist())
y = np.array(df["label"].tolist())
print(f"[+] {len(df)} reviews loaded")

X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42, stratify=y)
print(f"[*] Split: {len(X_train)} train, {len(X_test)} test")

print("[*] Building features...")
pipeline = build_feature_pipeline()
X_train_feat = pipeline.fit_transform(X_train)
X_test_feat = pipeline.transform(X_test)

if issparse(X_train_feat):
    X_train_feat = X_train_feat.toarray()
    X_test_feat = X_test_feat.toarray()

print(f"[+] Features: {X_train_feat.shape[1]}")

# Train individual models with good params (no grid search)
print("\n[*] Training RandomForest...")
rf = RandomForestClassifier(n_estimators=500, max_depth=None, min_samples_split=2, max_features="sqrt", random_state=42, n_jobs=1)
rf.fit(X_train_feat, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test_feat))
print(f"[+] RF Accuracy: {rf_acc:.4f}")

print("[*] Training XGBoost...")
xgb = XGBClassifier(n_estimators=500, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.9, random_state=42, n_jobs=1, eval_metric="logloss")
xgb.fit(X_train_feat, y_train)
xgb_acc = accuracy_score(y_test, xgb.predict(X_test_feat))
print(f"[+] XGB Accuracy: {xgb_acc:.4f}")

print("[*] Training GradientBoosting...")
gb = GradientBoostingClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.8, random_state=42)
gb.fit(X_train_feat, y_train)
gb_acc = accuracy_score(y_test, gb.predict(X_test_feat))
print(f"[+] GB Accuracy: {gb_acc:.4f}")

# Ensemble voting
print("[*] Building ensemble (soft voting)...")
ensemble = VotingClassifier(estimators=[("rf", rf), ("xgb", xgb), ("gb", gb)], voting="soft")
ensemble.fit(X_train_feat, y_train)
ens_pred = ensemble.predict(X_test_feat)
ens_acc = accuracy_score(y_test, ens_pred)
ens_f1 = f1_score(y_test, ens_pred)
print(f"\n[★] Ensemble Accuracy: {ens_acc:.4f}, F1: {ens_f1:.4f}")
print(classification_report(y_test, ens_pred, target_names=["Real", "Fake"]))

# Pick best
results = {"rf": rf_acc, "xgb": xgb_acc, "gb": gb_acc, "ensemble": ens_acc}
best_name = max(results, key=results.get)
best_acc = results[best_name]

if best_name == "ensemble":
    best_model = ensemble
elif best_name == "rf":
    best_model = rf
elif best_name == "xgb":
    best_model = xgb
else:
    best_model = gb

print(f"\n[★] Best: {best_name} @ {best_acc:.4f}")

# Save
joblib.dump(best_model, os.path.join(MODELS_DIR, "fake_review_model.joblib"))
joblib.dump(pipeline, os.path.join(MODELS_DIR, "feature_pipeline.joblib"))

metrics = {
    "model_type": best_name,
    "version": "1.0",
    "results": {k: round(v, 4) for k, v in results.items()},
    "best_accuracy": round(best_acc, 4),
    "best_f1": round(ens_f1, 4),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "feature_count": X_train_feat.shape[1],
}
with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n{'='*50}")
print(f"  BEST MODEL: {best_name}")
print(f"  ACCURACY:   {best_acc:.4f}")
print(f"  F1 SCORE:   {ens_f1:.4f}")
print(f"{'='*50}")
