"""
train.py  (Tier 3 — Advanced GNN)
-----------------------------------
Pipeline
--------
1. Build rich-feature dataset (4 node features, 300 graphs per class)
2. Train GCN, GraphSAGE, GAT, and GIN
3. Evaluate each on the held-out test set
4. Save trained model weights  (used by analysis.py)
5. Save to results/tier3/
       loss_curve_<model>.png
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
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tier3_advanced.dataset import RichGraphDataset, split_dataset, IN_CHANNELS
from tier3_advanced.models  import build_model
from data.simulate_graphs   import GRAPH_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES = [GRAPH_TYPES[i] for i in range(3)]
DEVICE      = torch.device("cpu")

EPOCHS     = 60
BATCH_SIZE = 32
LR         = 1e-3
SEED       = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Training helpers ──────────────────────────────────────────────────────────

def train_epoch(model, loader, optimiser, scheduler):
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
    scheduler.step()
    return total_loss / len(loader.dataset)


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


# ── Per-model training run ────────────────────────────────────────────────────

def run_model(model_name, train_loader, val_loader, test_loader, summary_lines):
    print(f"\n  --- {model_name} ---")
    model     = build_model(model_name, IN_CHANNELS).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)

    train_losses, val_accs = [], []

    for epoch in range(1, EPOCHS + 1):
        loss              = train_epoch(model, train_loader, optimiser, scheduler)
        val_acc, _, _, _  = evaluate(model, val_loader)
        train_losses.append(loss)
        val_accs.append(val_acc)
        if epoch % 10 == 0:
            print(f"    Epoch {epoch:3d}  loss={loss:.4f}  val_acc={val_acc:.4f}")

    # ── Test results ──────────────────────────────────────────────────────────
    acc, f1, y_true, y_pred = evaluate(model, test_loader)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    line   = f"{model_name:<12}  accuracy={acc:.4f}  macro-F1={f1:.4f}"
    print(f"\n  {line}")
    print(report)
    summary_lines.append(line)

    # ── Save loss / accuracy curves ───────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, color="steelblue")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} — Training Loss")

    ax2.plot(val_accs, color="darkorange")
    ax2.set_ylim(0, 1.05); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{model_name} — Validation Accuracy")
    plt.tight_layout()
    curve_path = os.path.join(RESULTS_DIR, f"loss_curve_{model_name}.png")
    plt.savefig(curve_path, dpi=150); plt.close()
    print(f"  Saved → {curve_path}")

    # ── Save model weights for analysis.py ───────────────────────────────────
    weights_path = os.path.join(RESULTS_DIR, f"weights_{model_name}.pt")
    torch.save(model.state_dict(), weights_path)

    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("TIER 3 — Advanced GNNs: GCN vs GraphSAGE vs GAT vs GIN")
    print("=" * 60)
    set_seed(SEED)

    print("\n[1/3] Building dataset ...")
    dataset = RichGraphDataset(n_graphs_per_class=300, n_nodes=100)
    train_data, val_data, test_data = split_dataset(dataset, seed=SEED)
    print(f"  Train: {len(train_data)}  Val: {len(val_data)}  Test: {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE)

    print(f"\n[2/3] Training all models for {EPOCHS} epochs ...")
    summary_lines = []
    trained_models = {}
    for name in ["GCN", "GraphSAGE", "GAT", "GIN"]:
        trained_models[name] = run_model(
            name, train_loader, val_loader, test_loader, summary_lines
        )

    # ── Accuracy comparison bar chart ─────────────────────────────────────────
    print("\n[3/3] Saving comparison chart and summary ...")
    model_names = [l.split()[0] for l in summary_lines]
    accuracies  = [float(l.split("accuracy=")[1].split()[0]) for l in summary_lines]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(model_names, accuracies, color=["steelblue", "darkorange", "mediumpurple", "seagreen"])
    ax.set_ylim(0.9, 1.01)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Tier 3 — Model Comparison")
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{acc:.4f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    chart_path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(chart_path, dpi=150); plt.close()
    print(f"  Saved → {chart_path}")

    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Tier 3 — Advanced GNN Results\n")
        f.write("=" * 50 + "\n")
        for line in summary_lines:
            f.write(line + "\n")
    print(f"  Saved → {summary_path}")
    print("\nDone.  Run analysis.py next for t-SNE and confusion matrices.")


if __name__ == "__main__":
    main()
