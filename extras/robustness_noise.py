"""
robustness_noise.py
--------------------
Stress-tests each classifier by progressively removing edges from test
graphs and measuring how quickly accuracy degrades.

Why this matters
----------------
  A model that reaches 100% on clean graphs may be brittle — a few missing
  edges could collapse its predictions. This experiment answers: which
  approach (classical ML vs GNN) is more structurally robust?

Experiment design
-----------------
  - 150 test graphs (50 per class), all 100 nodes, generated once (clean)
  - Noise = fraction of edges removed uniformly at random (0 % → 50 %)
  - Same graphs are re-corrupted at each noise level for a fair comparison
  - 3 models:
      SVM (Tier 1)  — hand-crafted structural features + RBF SVM
      GCN (Tier 3)  — GNN with 4 node features
      GIN (Tier 3)  — most expressive GNN

Outputs
-------
  results/extras/robustness/
    accuracy_vs_noise.png      — overall accuracy per model vs noise level
    per_class_vs_noise.png     — separate curve per graph type × model
"""

import os
import sys
import random
import warnings
import numpy as np
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.svm             import SVC
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.simulate_graphs       import (generate_watts_strogatz,
                                        generate_barabasi_albert,
                                        generate_random_regular, GRAPH_TYPES)
from tier1_classical.extract_features import extract_features, build_dataset
from tier3_advanced.dataset     import nx_to_pyg, IN_CHANNELS
from tier3_advanced.models      import build_model

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "extras", "robustness")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES  = [GRAPH_TYPES[i] for i in range(3)]
DEVICE       = torch.device("cpu")
N_NODES      = 100
N_PER_CLASS  = 50                                    # test graphs per class
NOISE_LEVELS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]  # % edges removed
GENERATORS   = [generate_watts_strogatz,
                generate_barabasi_albert,
                generate_random_regular]

MODEL_COLORS  = {"SVM (Tier 1)": "#4C72B0",
                 "GCN (Tier 3)": "#DD8452",
                 "GIN (Tier 3)": "#55A868"}
MODEL_MARKERS = {"SVM (Tier 1)": "o",
                 "GCN (Tier 3)": "s",
                 "GIN (Tier 3)": "^"}
CLASS_COLORS  = ["#9b59b6", "#e74c3c", "#2ecc71"]


# ── Noise function ────────────────────────────────────────────────────────────

def corrupt(G: nx.Graph, removal_pct: int) -> nx.Graph:
    """Remove `removal_pct`% of edges chosen uniformly at random."""
    if removal_pct == 0:
        return G.copy()
    edges    = list(G.edges())
    n_remove = max(1, int(len(edges) * removal_pct / 100))
    to_remove = random.sample(edges, min(n_remove, len(edges)))
    H = G.copy()
    H.remove_edges_from(to_remove)
    return H


# ── Tier 1 SVM ────────────────────────────────────────────────────────────────

def train_svm(n_per_class: int = 200):
    print("  Training SVM on clean graphs ...")
    X, y    = build_dataset(n_graphs_per_class=n_per_class, n_nodes=N_NODES)
    scaler  = StandardScaler()
    X_s     = scaler.fit_transform(X)
    svm     = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm.fit(X_s, y)
    return svm, scaler


def predict_svm(graphs_labels, svm, scaler):
    rows, labels = [], []
    for G, lbl in graphs_labels:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feat = extract_features(G)
        rows.append(feat)
        labels.append(lbl)
    X = np.nan_to_num(np.array(rows), nan=0.0, posinf=0.0, neginf=0.0)
    preds = svm.predict(scaler.transform(X))
    return np.array(preds), np.array(labels)


# ── Tier 3 GNN ────────────────────────────────────────────────────────────────

def load_gnn(name: str):
    model = build_model(name, IN_CHANNELS).to(DEVICE)
    model.load_state_dict(
        torch.load(os.path.join(WEIGHTS_DIR, f"weights_{name}.pt"), map_location=DEVICE)
    )
    model.eval()
    return model


@torch.no_grad()
def predict_gnn(graphs_labels, model):
    y_true, y_pred = [], []
    for G, lbl in graphs_labels:
        y_true.append(lbl)
        if G.number_of_edges() == 0:
            # Fully disconnected after noise — all nodes isolated.
            # Features are all-zero; model will predict the most common class.
            y_pred.append(0)
            continue
        data  = nx_to_pyg(G, lbl)
        batch = torch.zeros(G.number_of_nodes(), dtype=torch.long)
        pred  = model(data.x, data.edge_index, batch).argmax(dim=1).item()
        y_pred.append(pred)
    return np.array(y_pred), np.array(y_true)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_overall(noise_levels, results):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, accs in results.items():
        ax.plot(noise_levels, accs,
                marker=MODEL_MARKERS[name], color=MODEL_COLORS[name],
                label=name, linewidth=2.2, markersize=7)
    ax.axhline(1 / 3, color="gray", linestyle="--", linewidth=1,
               alpha=0.6, label="random baseline (33%)")
    ax.set_xlabel("Edge Removal Rate (%)", fontsize=12)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title("Model Robustness Under Edge Removal Noise", fontsize=13,
                 fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "accuracy_vs_noise.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_per_class(noise_levels, per_class):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, cls_name, cls_color in zip(axes, CLASS_NAMES, CLASS_COLORS):
        for model_name in per_class:
            accs = per_class[model_name][cls_name]
            ax.plot(noise_levels, accs,
                    marker=MODEL_MARKERS[model_name],
                    color=MODEL_COLORS[model_name],
                    label=model_name, linewidth=2, markersize=6)
        ax.axhline(1 / 3, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_title(cls_name, fontsize=12, fontweight="bold", color=cls_color)
        ax.set_xlabel("Edge Removal (%)")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    plt.suptitle("Per-Class Accuracy Under Edge Removal Noise",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "per_class_vs_noise.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print("=" * 60)
    print("Robustness Under Edge Removal Noise")
    print("=" * 60)

    # ── 1. Generate clean test graphs ─────────────────────────────────────────
    print(f"\n[1/4] Generating {N_PER_CLASS * 3} clean test graphs ...")
    test_graphs = []
    for lbl, gen in enumerate(GENERATORS):
        for _ in range(N_PER_CLASS):
            test_graphs.append((gen(N_NODES), lbl))
    print(f"  Done. ({len(test_graphs)} graphs)")

    # ── 2. Train Tier 1 SVM ───────────────────────────────────────────────────
    print("\n[2/4] Training Tier 1 SVM ...")
    svm, scaler = train_svm(n_per_class=200)

    # ── 3. Load Tier 3 GNNs ───────────────────────────────────────────────────
    print("\n[3/4] Loading Tier 3 models ...")
    gcn_model = load_gnn("GCN")
    gin_model = load_gnn("GIN")

    # ── 4. Evaluate across noise levels ───────────────────────────────────────
    print("\n[4/4] Evaluating ...")
    print(f"  {'Noise':>6}  {'SVM':>7}  {'GCN':>7}  {'GIN':>7}")
    print("  " + "-" * 35)

    overall  = {"SVM (Tier 1)": [], "GCN (Tier 3)": [], "GIN (Tier 3)": []}
    per_class = {m: {c: [] for c in CLASS_NAMES} for m in overall}

    for noise in NOISE_LEVELS:
        corrupted = [(corrupt(G, noise), lbl) for G, lbl in test_graphs]

        # SVM
        preds, labels = predict_svm(corrupted, svm, scaler)
        overall["SVM (Tier 1)"].append(accuracy_score(labels, preds))
        for ci, cn in enumerate(CLASS_NAMES):
            mask = labels == ci
            per_class["SVM (Tier 1)"][cn].append(
                accuracy_score(labels[mask], preds[mask]) if mask.any() else 0.0)

        # GCN
        preds, labels = predict_gnn(corrupted, gcn_model)
        overall["GCN (Tier 3)"].append(accuracy_score(labels, preds))
        for ci, cn in enumerate(CLASS_NAMES):
            mask = labels == ci
            per_class["GCN (Tier 3)"][cn].append(
                accuracy_score(labels[mask], preds[mask]) if mask.any() else 0.0)

        # GIN
        preds, labels = predict_gnn(corrupted, gin_model)
        overall["GIN (Tier 3)"].append(accuracy_score(labels, preds))
        for ci, cn in enumerate(CLASS_NAMES):
            mask = labels == ci
            per_class["GIN (Tier 3)"][cn].append(
                accuracy_score(labels[mask], preds[mask]) if mask.any() else 0.0)

        print(f"  {noise:>5}%  "
              f"{overall['SVM (Tier 1)'][-1]:>7.3f}  "
              f"{overall['GCN (Tier 3)'][-1]:>7.3f}  "
              f"{overall['GIN (Tier 3)'][-1]:>7.3f}")

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_overall(NOISE_LEVELS, overall)
    plot_per_class(NOISE_LEVELS, per_class)
    print("\nDone.")


if __name__ == "__main__":
    main()
