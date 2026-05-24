"""
train.py  (Tier 2 — GNN)
-------------------------
Pipeline
--------
1. Build a PyG dataset (all 3 graph types, 300 graphs each)
2. Split into train / val / test
3. Train GCN, GraphSAGE, and GAT, tracking loss and accuracy per epoch
4. Evaluate on the held-out test set
5. Save to results/tier2/
       loss_curve_<model>.png
       confusion_matrix_<model>.png
       results_summary.txt
"""

import os
import sys
import random
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tier2_gnn.dataset import GraphTypeDataset, split_dataset
from tier2_gnn.model   import build_model
from data.simulate_graphs import GRAPH_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier2")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES = [GRAPH_TYPES[i] for i in range(3)]
DEVICE      = torch.device("cpu")

# ── Hyper-parameters ──────────────────────────────────────────────────────────
EPOCHS     = 50
BATCH_SIZE = 32
LR         = 1e-3
SEED       = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── One epoch of training ─────────────────────────────────────────────────────

def train_epoch(model, loader, optimiser):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimiser.zero_grad()
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss   = F.cross_entropy(logits, batch.y)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch  = batch.to(DEVICE)
        logits = model(batch.x, batch.edge_index, batch.batch)
        preds  = logits.argmax(dim=1)
        y_true.extend(batch.y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    return acc, f1, y_true, y_pred


# ── Plots ─────────────────────────────────────────────────────────────────────

def save_loss_curve(train_losses, val_accs, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title(f"{model_name} — Training Loss")

    ax2.plot(val_accs)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{model_name} — Validation Accuracy")
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"loss_curve_{model_name.replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def save_confusion_matrix(y_true, y_pred, model_name):
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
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


# ── Main ──────────────────────────────────────────────────────────────────────

def run_model(model_name, train_loader, val_loader, test_loader, summary_lines):
    print(f"\n  --- {model_name} ---")
    model     = build_model(model_name).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)

    train_losses, val_accs = [], []

    for epoch in range(1, EPOCHS + 1):
        loss         = train_epoch(model, train_loader, optimiser)
        val_acc, _, _, _ = evaluate(model, val_loader)
        train_losses.append(loss)
        val_accs.append(val_acc)
        if epoch % 10 == 0:
            print(f"    Epoch {epoch:3d}  loss={loss:.4f}  val_acc={val_acc:.4f}")

    # Test evaluation
    acc, f1, y_true, y_pred = evaluate(model, test_loader)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    line   = f"{model_name:<15}  accuracy={acc:.4f}  macro-F1={f1:.4f}"
    print(f"\n  {line}")
    print(report)
    summary_lines.append(line)

    save_loss_curve(train_losses, val_accs, model_name)
    save_confusion_matrix(y_true, y_pred, model_name)


def main():
    print("=" * 60)
    print("TIER 2 — Graph Neural Networks (GCN vs GraphSAGE vs GAT)")
    print("=" * 60)
    set_seed(SEED)

    # ── 1. Dataset ────────────────────────────────────────────────────────────
    print("\n[1/3] Building dataset ...")
    dataset = GraphTypeDataset(n_graphs_per_class=300, n_nodes=100)
    print(f"  Total graphs: {len(dataset)}")

    train_data, val_data, test_data = split_dataset(dataset, seed=SEED)
    print(f"  Train: {len(train_data)}  Val: {len(val_data)}  Test: {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE)

    # ── 2. Train models ───────────────────────────────────────────────────────
    print(f"\n[2/3] Training models for {EPOCHS} epochs ...")
    summary_lines = []
    for model_name in ["GCN", "GraphSAGE", "GAT"]:
        run_model(model_name, train_loader, val_loader, test_loader, summary_lines)

    # ── 3. Write summary ──────────────────────────────────────────────────────
    print("\n[3/3] Saving summary ...")
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Tier 2 — GNN Results\n")
        f.write("=" * 50 + "\n")
        for line in summary_lines:
            f.write(line + "\n")
    print(f"  Saved → {summary_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
