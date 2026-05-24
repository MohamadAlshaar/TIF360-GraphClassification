"""
model.py  (Tier 2 — GNN)
-------------------------
Three graph-level classifiers built with PyTorch Geometric:

  GCNClassifier    — uses GCNConv (Kipf & Welling 2017)
  SAGEClassifier   — uses SAGEConv (Hamilton et al. 2017)
  GATClassifier    — uses GATConv (Velickovic et al. 2018)

Both share the same architecture pattern:
  [GNN layers with ReLU]  →  global mean pool  →  [MLP head]  →  3 logits

Architecture
------------
  in_channels  : 1  (normalised node degree)
  hidden_dim   : 64
  num_layers   : 3  (GNN message-passing steps)
  out_classes  : 3  (WS / BA / RR)

Why global mean pooling?
  We need a single fixed-size vector per graph regardless of how many nodes
  it has. Mean pooling averages all node embeddings — simple and effective.
"""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_mean_pool


# ── Shared MLP head ───────────────────────────────────────────────────────────

class _MLPHead(nn.Module):
    def __init__(self, hidden_dim: int, out_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, out_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ── GCN classifier ────────────────────────────────────────────────────────────

class GCNClassifier(nn.Module):
    """
    Graph Convolutional Network for graph-level classification.
    3 GCNConv layers → global mean pool → 2-layer MLP.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, out_classes: int = 3):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim,  hidden_dim)
        self.conv3 = GCNConv(hidden_dim,  hidden_dim)
        self.head  = _MLPHead(hidden_dim, out_classes)

    def forward(self, x, edge_index, batch):
        # Message passing
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        # Graph-level readout
        x = global_mean_pool(x, batch)
        return self.head(x)


# ── GraphSAGE classifier ──────────────────────────────────────────────────────

class SAGEClassifier(nn.Module):
    """
    GraphSAGE for graph-level classification.
    3 SAGEConv layers → global mean pool → 2-layer MLP.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, out_classes: int = 3):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim,  hidden_dim)
        self.conv3 = SAGEConv(hidden_dim,  hidden_dim)
        self.head  = _MLPHead(hidden_dim, out_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.head(x)


# ── Graph Attention classifier ───────────────────────────────────────────────

class GATClassifier(nn.Module):
    """
    Graph Attention Network for graph-level classification.
    Multi-head attention learns how strongly each node should aggregate from
    each neighbour instead of using a fixed average.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, out_classes: int = 3):
        super().__init__()
        heads = 4
        per_head = hidden_dim // heads
        self.conv1 = GATConv(in_channels, per_head, heads=heads, dropout=0.2)
        self.conv2 = GATConv(hidden_dim, per_head, heads=heads, dropout=0.2)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=0.2)
        self.head  = _MLPHead(hidden_dim, out_classes)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.head(x)


# ── Factory function ──────────────────────────────────────────────────────────

def build_model(name: str) -> nn.Module:
    """
    Parameters
    ----------
    name : "GCN", "GraphSAGE", or "GAT"
    """
    if name == "GCN":
        return GCNClassifier()
    if name == "GraphSAGE":
        return SAGEClassifier()
    if name == "GAT":
        return GATClassifier()
    raise ValueError(f"Unknown model name '{name}'. Choose 'GCN', 'GraphSAGE', or 'GAT'.")
