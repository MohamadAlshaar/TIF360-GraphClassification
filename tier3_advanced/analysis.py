"""
analysis.py  (Tier 3 — Advanced GNN)
--------------------------------------
Post-training analysis. Requires trained weights saved by train.py.

Produces
--------
  results/tier3/
    confusion_matrix_<model>.png   — per-class prediction breakdown
    tsne_embeddings.png            — 2-D t-SNE of learned graph embeddings
                                     (one point per test graph, coloured by
                                     true class, shaped by model)
    tsne_<model>.png               — individual t-SNE per model
    ablation_bar.png               — accuracy: full features vs degree-only

What t-SNE shows
----------------
  We extract the 32-dimensional graph embedding (output of the MLP hidden
  layer, before the final classifier) for every test graph, then project to
  2-D with t-SNE. Well-separated clusters indicate the model has learned a
  meaningful representation of each graph type.

Ablation
--------
  We retrain a lightweight version of each model with only 1 node feature
  (degree, as in Tier 2) and compare accuracy to the 4-feature version.
  This quantifies how much the richer features actually help.
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from torch_geometric.loader import DataLoader
from sklearn.manifold        import TSNE
from sklearn.metrics         import accuracy_score, f1_score, ConfusionMatrixDisplay

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tier3_advanced.dataset import RichGraphDataset, split_dataset, IN_CHANNELS
from tier3_advanced.models  import build_model
from data.simulate_graphs   import GRAPH_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
CLASS_NAMES = [GRAPH_TYPES[i] for i in range(3)]
COLORS      = ["#4C72B0", "#DD8452", "#55A868"]
DEVICE      = torch.device("cpu")

BATCH_SIZE  = 32
EPOCHS_ABL  = 60


# ── Load a saved model ────────────────────────────────────────────────────────

def load_model(name, in_channels):
    model = build_model(name, in_channels).to(DEVICE)
    weights_path = os.path.join(RESULTS_DIR, f"weights_{name}.pt")
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    return model


# ── Extract embeddings ────────────────────────────────────────────────────────

@torch.no_grad()
def get_embeddings(model, loader):
    embeddings, labels = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        emb   = model.embed(batch.x, batch.edge_index, batch.batch)
        embeddings.append(emb.cpu().numpy())
        labels.extend(batch.y.cpu().tolist())
    return np.vstack(embeddings), np.array(labels)


# ── Confusion matrix ──────────────────────────────────────────────────────────

@torch.no_grad()
def save_confusion_matrix(model, loader, model_name):
    y_true, y_pred = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        preds = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
        y_true.extend(batch.y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=CLASS_NAMES, cmap="Blues", colorbar=False
    )
    disp.ax_.set_title(f"Confusion Matrix — {model_name}")
    path = os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved → {path}")
    return y_true, y_pred


# ── t-SNE (per model + combined) ─────────────────────────────────────────────

def save_tsne(all_embeddings, all_labels, all_model_names):
    """
    One combined t-SNE plot with all models' embeddings overlaid
    (different markers per model, colours per class).
    """
    markers = ["o", "s", "D", "^"]
    fig, axes = plt.subplots(1, len(all_model_names), figsize=(6 * len(all_model_names), 5))

    for ax, (name, embs, labels) in zip(
        axes, zip(all_model_names, all_embeddings, all_labels)
    ):
        proj = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(embs)
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            mask = labels == cls_idx
            ax.scatter(
                proj[mask, 0], proj[mask, 1],
                c=COLORS[cls_idx], label=cls_name,
                alpha=0.7, s=25, edgecolors="none",
            )
        ax.set_title(f"t-SNE — {name}")
        ax.set_xticks([]); ax.set_yticks([])

    handles = [mpatches.Patch(color=COLORS[i], label=CLASS_NAMES[i]) for i in range(3)]
    axes[-1].legend(handles=handles, loc="upper right", fontsize=8)

    plt.suptitle("Learned Graph Embeddings (t-SNE)", y=1.02, fontsize=13)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "tsne_embeddings.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {path}")


# ── Ablation: 4 features vs 1 feature ────────────────────────────────────────

def run_ablation(dataset_4feat, test_loader_4feat):
    """
    Train degree-only (1 feature) models and compare accuracy to 4-feature.
    """
    from tier2_gnn.dataset import GraphTypeDataset, split_dataset as split2

    print("\n  Building degree-only dataset ...")
    dataset_1feat = GraphTypeDataset(n_graphs_per_class=300, n_nodes=100)
    tr1, va1, te1 = split2(dataset_1feat, seed=42)

    loader_tr1 = DataLoader(tr1, batch_size=BATCH_SIZE, shuffle=True)
    loader_te1 = DataLoader(te1, batch_size=BATCH_SIZE)

    results = {}  # model_name → {4feat_acc, 1feat_acc}

    for name in ["GCN", "GraphSAGE", "GAT", "GIN"]:
        # 4-feature accuracy (from saved weights)
        m4 = load_model(name, IN_CHANNELS)
        acc4, _, _, _ = _eval(m4, test_loader_4feat)

        # 1-feature: retrain from scratch
        print(f"  Retraining {name} with degree-only features ...")
        m1   = build_model(name, 1).to(DEVICE)
        opt  = torch.optim.Adam(m1.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_ABL)
        m1.train()
        for _ in range(EPOCHS_ABL):
            for batch in loader_tr1:
                batch = batch.to(DEVICE)
                opt.zero_grad()
                loss = F.cross_entropy(m1(batch.x, batch.edge_index, batch.batch), batch.y)
                loss.backward(); opt.step()
            sched.step()
        acc1, _, _, _ = _eval(m1, loader_te1)

        results[name] = {"4 features": acc4, "degree only": acc1}
        print(f"    {name}: 4-feat={acc4:.4f}  degree-only={acc1:.4f}")

    return results


@torch.no_grad()
def _eval(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        preds = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
        y_true.extend(batch.y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    return acc, f1, y_true, y_pred


def save_ablation_chart(results):
    model_names = list(results.keys())
    x      = np.arange(len(model_names))
    width  = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars4 = ax.bar(x - width/2, [results[m]["4 features"]   for m in model_names],
                   width, label="4 features (rich)", color="steelblue")
    bars1 = ax.bar(x + width/2, [results[m]["degree only"]  for m in model_names],
                   width, label="degree only (Tier 2)", color="lightsteelblue")

    ax.set_xticks(x); ax.set_xticklabels(model_names)
    ax.set_ylim(0.8, 1.02)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Ablation: Rich Features vs Degree-Only Node Features")
    ax.legend()

    for bar in list(bars4) + list(bars1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "ablation_bar.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("TIER 3 — Analysis: Confusion Matrices, t-SNE, Ablation")
    print("=" * 60)

    # Rebuild dataset with same seed so test split matches train.py
    print("\n[1/3] Rebuilding dataset ...")
    dataset = RichGraphDataset(n_graphs_per_class=300, n_nodes=100)
    _, _, test_data = split_dataset(dataset, seed=42)
    test_loader     = DataLoader(test_data, batch_size=BATCH_SIZE)
    print(f"  Test graphs: {len(test_data)}")

    # ── Confusion matrices + embeddings ───────────────────────────────────────
    print("\n[2/3] Generating confusion matrices and t-SNE ...")
    all_embeddings, all_labels, model_names = [], [], []

    for name in ["GCN", "GraphSAGE", "GAT", "GIN"]:
        print(f"\n  {name}")
        model = load_model(name, IN_CHANNELS)
        save_confusion_matrix(model, test_loader, name)
        embs, labels = get_embeddings(model, test_loader)
        all_embeddings.append(embs)
        all_labels.append(labels)
        model_names.append(name)

    save_tsne(all_embeddings, all_labels, model_names)

    # ── Ablation ──────────────────────────────────────────────────────────────
    print("\n[3/3] Running ablation study ...")
    ablation_results = run_ablation(dataset, test_loader)
    save_ablation_chart(ablation_results)

    print("\nAll analysis complete.")


if __name__ == "__main__":
    main()
