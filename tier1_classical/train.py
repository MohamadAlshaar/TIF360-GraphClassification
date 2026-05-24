"""
train.py  (Tier 1 — Classical ML)
----------------------------------
Pipeline
--------
1. Generate graphs from all three classes
2. Extract hand-crafted structural features
3. Train three classifiers:
     - Logistic Regression
     - Random Forest
     - Support Vector Machine (RBF kernel)
4. Evaluate on a held-out test set
5. Save results to  results/tier1/
       confusion_matrix_<model>.png
       results_summary.txt
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.metrics         import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

# Make sure the project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tier1_classical.extract_features import build_dataset, FEATURE_NAMES
from data.simulate_graphs import GRAPH_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier1")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES = [GRAPH_TYPES[i] for i in range(3)]


# ── Helpers ───────────────────────────────────────────────────────────────────

def save_confusion_matrix(model, X_test, y_test, model_name):
    disp = ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=CLASS_NAMES,
        cmap="Blues",
        colorbar=False,
    )
    disp.ax_.set_title(f"Confusion Matrix — {model_name}")
    path = os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def evaluate(model, X_test, y_test, model_name, summary_lines):
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES)

    line = f"{model_name:<30}  accuracy={acc:.4f}  macro-F1={f1:.4f}"
    print(f"\n{line}")
    print(report)
    summary_lines.append(line)

    save_confusion_matrix(model, X_test, y_test, model_name)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Build dataset ──────────────────────────────────────────────────────
    print("=" * 60)
    print("TIER 1 — Classical ML on Hand-Crafted Graph Features")
    print("=" * 60)
    print("\n[1/4] Generating graphs and extracting features ...")
    X, y = build_dataset(n_graphs_per_class=200, n_nodes=100)
    print(f"  Dataset shape: X={X.shape}, y={y.shape}")

    # ── 2. Train / val / test split ───────────────────────────────────────────
    print("\n[2/4] Splitting data  (70% train / 15% val / 15% test) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_test, y_test, test_size=0.50, random_state=42, stratify=y_test
    )
    print(f"  Train: {len(y_train)}  Val: {len(y_val)}  Test: {len(y_test)}")

    # ── 3. Scale features (important for LR and SVM) ─────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── 4. Define models ──────────────────────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, solver="saga", random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF)":           SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
    }

    # ── 5. Train and evaluate ─────────────────────────────────────────────────
    print("\n[3/4] Training and evaluating models ...")
    summary_lines = []
    for name, model in models.items():
        print(f"\n  --- {name} ---")
        model.fit(X_train, y_train)
        evaluate(model, X_test, y_test, name, summary_lines)

    # ── 6. Feature importance (Random Forest only) ────────────────────────────
    print("\n[4/4] Plotting Random Forest feature importances ...")
    rf     = models["Random Forest"]
    imps   = rf.feature_importances_
    order  = np.argsort(imps)[::-1]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(FEATURE_NAMES)), imps[order])
    ax.set_xticks(range(len(FEATURE_NAMES)))
    ax.set_xticklabels([FEATURE_NAMES[i] for i in order], rotation=40, ha="right")
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest — Feature Importances")
    plt.tight_layout()
    imp_path = os.path.join(RESULTS_DIR, "feature_importances.png")
    plt.savefig(imp_path, dpi=150)
    plt.close()
    print(f"  Saved → {imp_path}")

    # ── 7. Write summary text file ────────────────────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Tier 1 — Classical ML Results\n")
        f.write("=" * 50 + "\n")
        for line in summary_lines:
            f.write(line + "\n")
    print(f"\n  Summary saved → {summary_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
