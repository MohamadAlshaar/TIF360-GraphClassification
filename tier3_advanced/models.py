"""
models.py  (Tier 3 — Advanced GNN)
------------------------------------
Three graph-level classifiers for direct comparison:

  GCNClassifier    — GCNConv  (spectral-based, Kipf & Welling 2017)
  SAGEClassifier   — SAGEConv (inductive sampling, Hamilton et al. 2017)
  GATClassifier    — GATConv  (attention-based, Velickovic et al. 2018)
  GINClassifier    — GINConv  (maximally expressive up to 1-WL test,
                               Xu et al. 2019 "How Powerful are GNNs?")

Architecture (same for all three)
----------------------------------
  4 GNN layers  →  global mean pool  →  BN  →  2-layer MLP  →  3 logits

Why GIN is theoretically stronger
----------------------------------
  GCN and SAGE aggregate neighbour features by averaging, which means they
  cannot distinguish certain non-isomorphic graphs that differ only in
  multiset structure. GIN uses a sum aggregator with a learnable epsilon,
  which is proven to be as powerful as the Weisfeiler-Leman graph isomorphism
  test — the strongest possible 1-hop test.

  In practice on this dataset the difference may be small because the graphs
  are already well-separated by degree features, but GIN will typically learn
  a better-structured embedding space (visible in the t-SNE plot).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, SAGEConv, GATConv, GINConv,
    global_mean_pool, BatchNorm,
)


HIDDEN_DIM  = 64
NUM_LAYERS  = 4
OUT_CLASSES = 3


# ── Shared readout + classifier head ─────────────────────────────────────────

class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn  = BatchNorm(HIDDEN_DIM)
        self.fc1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2)
        self.fc2 = nn.Linear(HIDDEN_DIM // 2, OUT_CLASSES)

    def forward(self, x, batch):
        x = global_mean_pool(x, batch)  # [n_graphs, hidden]
        x = self.bn(x)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.fc2(x)

    def embed(self, x, batch):
        """Return the graph embedding (before final linear) for t-SNE."""
        x = global_mean_pool(x, batch)
        x = self.bn(x)
        x = F.relu(self.fc1(x))
        return x


# ── GCN ───────────────────────────────────────────────────────────────────────

class GCNClassifier(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, HIDDEN_DIM))
        for _ in range(NUM_LAYERS - 1):
            self.convs.append(GCNConv(HIDDEN_DIM, HIDDEN_DIM))
        self.head = _Head()

    def _encode(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x

    def forward(self, x, edge_index, batch):
        return self.head(self._encode(x, edge_index), batch)

    def embed(self, x, edge_index, batch):
        return self.head.embed(self._encode(x, edge_index), batch)


# ── GraphSAGE ─────────────────────────────────────────────────────────────────

class SAGEClassifier(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, HIDDEN_DIM))
        for _ in range(NUM_LAYERS - 1):
            self.convs.append(SAGEConv(HIDDEN_DIM, HIDDEN_DIM))
        self.head = _Head()

    def _encode(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x

    def forward(self, x, edge_index, batch):
        return self.head(self._encode(x, edge_index), batch)

    def embed(self, x, edge_index, batch):
        return self.head.embed(self._encode(x, edge_index), batch)


# ── Graph Attention Network ──────────────────────────────────────────────────

class GATClassifier(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        heads = 4
        per_head = HIDDEN_DIM // heads
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, per_head, heads=heads, dropout=0.2))
        for _ in range(NUM_LAYERS - 2):
            self.convs.append(GATConv(HIDDEN_DIM, per_head, heads=heads, dropout=0.2))
        self.convs.append(GATConv(HIDDEN_DIM, HIDDEN_DIM, heads=1, concat=False, dropout=0.2))
        self.head = _Head()

    def _encode(self, x, edge_index):
        for conv in self.convs:
            x = F.elu(conv(x, edge_index))
        return x

    def forward(self, x, edge_index, batch):
        return self.head(self._encode(x, edge_index), batch)

    def embed(self, x, edge_index, batch):
        return self.head.embed(self._encode(x, edge_index), batch)


# ── GIN ───────────────────────────────────────────────────────────────────────

def _gin_mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    """Two-layer MLP used inside each GINConv — required by the GIN paper."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


class GINClassifier(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GINConv(_gin_mlp(in_channels, HIDDEN_DIM), train_eps=True))
        for _ in range(NUM_LAYERS - 1):
            self.convs.append(GINConv(_gin_mlp(HIDDEN_DIM, HIDDEN_DIM), train_eps=True))
        self.head = _Head()

    def _encode(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x

    def forward(self, x, edge_index, batch):
        return self.head(self._encode(x, edge_index), batch)

    def embed(self, x, edge_index, batch):
        return self.head.embed(self._encode(x, edge_index), batch)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(name: str, in_channels: int) -> nn.Module:
    """
    Parameters
    ----------
    name        : "GCN" | "GraphSAGE" | "GAT" | "GIN"
    in_channels : number of node features (4 in Tier 3)
    """
    registry = {
        "GCN":       GCNClassifier,
        "GraphSAGE": SAGEClassifier,
        "GAT":       GATClassifier,
        "GIN":       GINClassifier,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(registry)}")
    return registry[name](in_channels)
