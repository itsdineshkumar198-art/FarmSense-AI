"""
train_model.py
--------------
Trains and evaluates multiple ML models on the Crop Recommendation dataset.
Models: SVM, K-Nearest Neighbours, Gradient Boosting Classifier

Saves the best model and evaluation outputs to disk.

Run this script ONCE before launching app.py:
    python train_model.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "Crop_recommendation.csv")
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load dataset ───────────────────────────────────────────────────────────
print("[INFO] Loading dataset …")
df = pd.read_csv(DATA_PATH)
print(f"       Rows: {len(df)} | Columns: {list(df.columns)}")

# ── 2. Prepare features & labels ─────────────────────────────────────────────
FEATURE_COLS = ["Nitrogen","phosphorus","potassium","temperature", "humidity", "ph", "rainfall"]
TARGET_COL   = "label"

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"[INFO] Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# ── 3. Define models ──────────────────────────────────────────────────────────
models = {
    "SVM (RBF Kernel)":          SVC(kernel="rbf", probability=True, random_state=42),
    "K-Nearest Neighbours":      KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting":         GradientBoostingClassifier(n_estimators=100, random_state=42),
}

# ── 4. Train & evaluate each model ───────────────────────────────────────────
results    = {}
best_name  = None
best_acc   = 0.0
best_model = None

for name, clf in models.items():
    print(f"\n[TRAIN] {name} …")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    results[name] = {
        "model":    clf,
        "accuracy": acc,
        "preds":    preds,
        "report":   classification_report(y_test, preds, target_names=le.classes_),
        "cm":       confusion_matrix(y_test, preds),
    }
    print(f"       Accuracy: {acc:.4f}")
    if acc > best_acc:
        best_acc   = acc
        best_name  = name
        best_model = clf

print(f"\n[BEST] {best_name} with accuracy = {best_acc:.4f}")

# ── 5. Save artefacts ─────────────────────────────────────────────────────────
joblib.dump(best_model, os.path.join(MODEL_DIR, "crop_model.pkl"))
joblib.dump(scaler,     os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(le,         os.path.join(MODEL_DIR, "label_encoder.pkl"))

eval_summary = {
    "best_model_name": best_name,
    "best_accuracy":   best_acc,
    "feature_cols":    FEATURE_COLS,
    "results": {
        n: {
            "accuracy": r["accuracy"],
            "report":   r["report"],
            "cm":       r["cm"],
        }
        for n, r in results.items()
    },
}
joblib.dump(eval_summary, os.path.join(MODEL_DIR, "eval_summary.pkl"))
print("[INFO] Model and evaluation data saved.")

# ── 6. Confusion matrix for best model ───────────────────────────────────────
print("[INFO] Generating confusion matrix …")
cm = results[best_name]["cm"]
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_, ax=ax,
)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=15, fontweight="bold", color="#1A3C5E")
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# ── 7. Feature importance via Gradient Boosting ───────────────────────────────
if "Gradient Boosting" in results:
    print("[INFO] Generating feature importance plot …")
    gb_model    = results["Gradient Boosting"]["model"]
    importances = gb_model.feature_importances_
    feat_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": importances})
    feat_df = feat_df.sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(feat_df["Feature"], feat_df["Importance"], color="#2563EB")
    ax.set_title("Feature Importance — Gradient Boosting", fontsize=13, fontweight="bold", color="#1A3C5E")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

# ── 8. Model comparison chart ─────────────────────────────────────────────────
print("[INFO] Generating model comparison chart …")
names  = list(results.keys())
accs   = [results[n]["accuracy"] for n in names]
colors = ["#2563EB" if n == best_name else "#93C5FD" for n in names]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(names, accs, color=colors, edgecolor="white", width=0.5)
ax.set_ylim(0.80, 1.02)
ax.set_ylabel("Accuracy")
ax.set_title("Model Accuracy Comparison", fontsize=13, fontweight="bold", color="#1A3C5E")
for bar, acc in zip(bars, accs):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{acc:.4f}", ha="center", va="bottom", fontsize=11,
    )
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
plt.close()

print("\n[DONE] Training complete. Run:  streamlit run app.py")