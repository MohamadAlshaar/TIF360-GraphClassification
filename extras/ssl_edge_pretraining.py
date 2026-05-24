"""
Self-supervised edge-reconstruction pretraining for graph structure classification.

Place this file in your project root as:
    extras/ssl_edge_pretraining.py

Run from the project root:
    python3 extras/ssl_edge_pretraining.py

What it does
------------
1. Builds the same synthetic graph-family dataset used by Tier 2.
2. Pretrains a GCN encoder with a self-supervised masked-edge reconstruction task:
      given a graph with some edges removed, predict the missing edges.
3. Fine-tunes a graph classifier using the pretrained encoder.
4. Compares it with the same classifier trained from scratch.
5. Tests both models under edge-removal corruption.

Outputs
-------
results/extras/self_supervised_pretraining/results_summary.txt
results/extras/self_supervised_pretraining/robustness_pretrained_vs_scratch.png
"""

from __future__ import annotations

import copy
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import batched_negative_sampling, dropout_edge, degree

# Make project imports work when run from the project root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tier2_gnn.dataset import GraphTypeDataset, split_dataset  # noqa: E402


RESULTS_DIR = os.path.join("results", "extras", "self_supervised_pretraining")
os.makedirs(RESULTS_DIR, exist_ok=True)


@dataclass
class Config:
    seed: int = 42
    n_graphs_per_class: int = 300
    n_nodes: int = 100
    batch_size: int = 32
    hidden_dim: int = 64
    encoder_layers: int = 3
    pretrain_epochs: int = 60
    finetune_epochs: int = 120
    pretrain_mask_rate: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    robustness_rates: Tuple[float, ...] = (0.0, 0.10, 0.25, 0.40, 0.50)


CFG = Config()


class GCNEncoder(nn.Module):
    """Node-level encoder used for both link reconstruction and graph classification."""

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x


class GraphClassifier(nn.Module):
    """Graph-level classifier: encoder -> mean pooling -> MLP head."""

    def __init__(self, encoder: GCNEncoder, hidden_dim: int = 64, out_classes: int = 3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim // 2, out_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x, edge_index)
        graph_z = global_mean_pool(z, batch)
        return self.head(graph_z)


class EdgeReconstructionModel(nn.Module):
    """Self-supervised model with a dot-product edge decoder."""

    def __init__(self, encoder: GCNEncoder):
        super().__init__()
        self.encoder = encoder

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_label_index
        return (z[src] * z[dst]).sum(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        message_passing_edges: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encoder(x, message_passing_edges)
        return self.decode(z, edge_label_index)



def degree_features_from_edges(edge_index: torch.Tensor, batch: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Recompute normalized node-degree features from the currently observed edges.

    This is important for robustness tests: if edges are removed but x still stores
    the original degree, the classifier can accidentally see information from the
    uncorrupted graph.
    """
    deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float32)
    max_per_graph = torch.zeros(int(batch.max().item()) + 1, device=edge_index.device)
    max_per_graph.scatter_reduce_(0, batch, deg, reduce="amax", include_self=False)
    x = deg / (max_per_graph[batch] + 1e-8)
    return x.view(-1, 1)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders() -> Tuple[DataLoader, DataLoader, DataLoader]:
    dataset = GraphTypeDataset(n_graphs_per_class=CFG.n_graphs_per_class, n_nodes=CFG.n_nodes)
    train_set, val_set, test_set = split_dataset(dataset, train=0.70, val=0.15, seed=CFG.seed)
    return (
        DataLoader(train_set, batch_size=CFG.batch_size, shuffle=True),
        DataLoader(val_set, batch_size=CFG.batch_size, shuffle=False),
        DataLoader(test_set, batch_size=CFG.batch_size, shuffle=False),
    )


def pretrain_edge_reconstruction(
    train_loader: DataLoader,
    device: torch.device,
) -> GCNEncoder:
    encoder = GCNEncoder(hidden_dim=CFG.hidden_dim, num_layers=CFG.encoder_layers).to(device)
    model = EdgeReconstructionModel(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

    model.train()
    for epoch in range(1, CFG.pretrain_epochs + 1):
        losses: List[float] = []
        for batch in train_loader:
            batch = batch.to(device)

            # Remove a subset of edges from the message-passing graph.
            kept_edge_index, kept_mask = dropout_edge(
                batch.edge_index,
                p=CFG.pretrain_mask_rate,
                force_undirected=True,
                training=True,
            )
            positive_edges = batch.edge_index[:, ~kept_mask]
            if positive_edges.numel() == 0:
                continue

            # Sample non-edges inside each graph in the batch.
            # Important: sample negatives against the *full* original graph, not
            # only against the masked positive edges. Otherwise existing kept
            # edges may be mislabeled as negatives, making the SSL task random.
            negative_edges = batched_negative_sampling(
                batch.edge_index,
                batch.batch,
                num_neg_samples=positive_edges.size(1),
            )
            if negative_edges.numel() == 0:
                continue

            edge_label_index = torch.cat([positive_edges, negative_edges], dim=1)
            labels = torch.cat([
                torch.ones(positive_edges.size(1), device=device),
                torch.zeros(negative_edges.size(1), device=device),
            ])

            x_observed = degree_features_from_edges(kept_edge_index, batch.batch, batch.num_nodes)
            logits = model(x_observed, kept_edge_index, edge_label_index)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        if epoch == 1 or epoch % 10 == 0 or epoch == CFG.pretrain_epochs:
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            print(f"[pretrain] epoch {epoch:03d}/{CFG.pretrain_epochs}  loss={mean_loss:.4f}")

    return encoder


def train_classifier(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    pretrained_encoder: GCNEncoder | None = None,
) -> GraphClassifier:
    if pretrained_encoder is None:
        encoder = GCNEncoder(hidden_dim=CFG.hidden_dim, num_layers=CFG.encoder_layers)
    else:
        encoder = copy.deepcopy(pretrained_encoder)

    model = GraphClassifier(encoder, hidden_dim=CFG.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_val_f1 = -1.0

    for epoch in range(1, CFG.finetune_epochs + 1):
        model.train()
        losses: List[float] = []
        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = F.cross_entropy(logits, batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate_classifier(model, val_loader, device, edge_removal_rate=0.0)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 20 == 0 or epoch == CFG.finetune_epochs:
            print(
                f"[finetune] epoch {epoch:03d}/{CFG.finetune_epochs}  "
                f"loss={np.mean(losses):.4f}  val_acc={val_metrics['accuracy']:.4f}  "
                f"val_f1={val_metrics['macro_f1']:.4f}"
            )

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_classifier(
    model: GraphClassifier,
    loader: DataLoader,
    device: torch.device,
    edge_removal_rate: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    all_y: List[int] = []
    all_pred: List[int] = []

    for batch in loader:
        batch = batch.to(device)
        edge_index = batch.edge_index
        if edge_removal_rate > 0:
            edge_index, _ = dropout_edge(
                edge_index,
                p=edge_removal_rate,
                force_undirected=True,
                training=True,
            )

        # Recompute node features from the corrupted graph. Otherwise the
        # original degree feature leaks information about removed edges.
        x_observed = degree_features_from_edges(edge_index, batch.batch, batch.num_nodes)
        logits = model(x_observed, edge_index, batch.batch)
        pred = logits.argmax(dim=-1)
        all_y.extend(batch.y.detach().cpu().tolist())
        all_pred.extend(pred.detach().cpu().tolist())

    return {
        "accuracy": accuracy_score(all_y, all_pred),
        "macro_f1": f1_score(all_y, all_pred, average="macro"),
    }


def robustness_table(
    models: Dict[str, GraphClassifier],
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, List[Dict[str, float]]]:
    results: Dict[str, List[Dict[str, float]]] = {}
    for name, model in models.items():
        rows = []
        for rate in CFG.robustness_rates:
            metrics = evaluate_classifier(model, test_loader, device, edge_removal_rate=rate)
            metrics["edge_removal_rate"] = rate
            rows.append(metrics)
            print(
                f"[{name}] removal={rate:.2f}  "
                f"acc={metrics['accuracy']:.4f}  macro_f1={metrics['macro_f1']:.4f}"
            )
        results[name] = rows
    return results


def save_results(results: Dict[str, List[Dict[str, float]]]) -> None:
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Self-supervised edge-reconstruction pretraining\n")
        f.write("=" * 60 + "\n")
        f.write(f"Graphs per class: {CFG.n_graphs_per_class}\n")
        f.write(f"Nodes per graph: {CFG.n_nodes}\n")
        f.write(f"Split: 70/15/15 train/val/test\n")
        f.write(f"Pretraining task: masked-edge reconstruction\n")
        f.write(f"Pretraining mask rate: {CFG.pretrain_mask_rate}\n")
        f.write("Random baseline for 3 classes: 0.3333\n\n")
        for model_name, rows in results.items():
            f.write(f"{model_name}\n")
            for row in rows:
                f.write(
                    f"  edge_removal={row['edge_removal_rate']:.2f}  "
                    f"accuracy={row['accuracy']:.4f}  macro_f1={row['macro_f1']:.4f}\n"
                )
            f.write("\n")
    print(f"Saved summary -> {summary_path}")

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for model_name, rows in results.items():
        x = [100 * row["edge_removal_rate"] for row in rows]
        y = [row["accuracy"] for row in rows]
        ax.plot(x, y, marker="o", label=model_name)

    ax.axhline(1 / 3, linestyle="--", linewidth=1, label="Random baseline")
    ax.set_xlabel("Removed edges (%)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Robustness: supervised GCN vs self-supervised pretrained GCN")
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "robustness_pretrained_vs_scratch.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot -> {plot_path}")


def main() -> None:
    set_seed(CFG.seed)
    device = get_device()
    print(f"Using device: {device}")
    print("Building dataset...")
    train_loader, val_loader, test_loader = make_loaders()

    print("\n1) Training supervised GCN from scratch...")
    scratch_model = train_classifier(train_loader, val_loader, device, pretrained_encoder=None)

    print("\n2) Self-supervised pretraining with masked-edge reconstruction...")
    pretrained_encoder = pretrain_edge_reconstruction(train_loader, device)

    print("\n3) Fine-tuning pretrained GCN classifier...")
    pretrained_model = train_classifier(train_loader, val_loader, device, pretrained_encoder=pretrained_encoder)

    print("\n4) Robustness evaluation...")
    results = robustness_table(
        {
            "GCN from scratch": scratch_model,
            "GCN with edge-pretraining": pretrained_model,
        },
        test_loader,
        device,
    )
    save_results(results)


if __name__ == "__main__":
    main()
