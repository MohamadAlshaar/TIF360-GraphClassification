"""
dataset.py  (Tier 2 — GNN)
---------------------------
Builds a PyTorch Geometric dataset for graph-type classification.

Each sample is a graph with:
  - edge_index : COO edge connectivity  [2, num_edges]
  - x          : node features          [num_nodes, 1]
                 → normalised degree of each node
  - y          : integer class label    {0, 1, 2}
                   0 = Watts-Strogatz
                   1 = Barabasi-Albert
                   2 = Random-Regular

Why degree as a node feature?
  A GNN with no node features treats all nodes identically, which limits
  what it can learn. Providing each node's (normalised) degree gives the
  network a simple structural signal to build on.
"""

import random

import torch
import numpy as np
import networkx as nx
from torch_geometric.data import Data, Dataset

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.simulate_graphs import (
    generate_watts_strogatz,
    generate_barabasi_albert,
    generate_random_regular,
)


# ── Single graph → PyG Data ───────────────────────────────────────────────────

def nx_to_pyg(G: nx.Graph, label: int) -> Data:
    """Convert a NetworkX graph to a PyTorch Geometric Data object."""
    # Normalised degree as the sole node feature
    degrees = np.array([d for _, d in G.degree()], dtype=np.float32)
    degrees /= (degrees.max() + 1e-8)          # scale to [0, 1]
    x = torch.from_numpy(degrees).unsqueeze(1) # shape [n_nodes, 1]

    # Edge index in COO format
    A          = nx.adjacency_matrix(G).tocoo()
    edge_index = torch.tensor(
        np.vstack([A.row, A.col]), dtype=torch.long
    )

    return Data(x=x, edge_index=edge_index, y=torch.tensor(label))


# ── Dataset class ─────────────────────────────────────────────────────────────

class GraphTypeDataset(Dataset):
    """
    In-memory dataset containing graphs from all three classes.

    Parameters
    ----------
    n_graphs_per_class : int   number of graphs per class  (default 300)
    n_nodes            : int   nodes per graph              (default 100)
    """

    def __init__(self, n_graphs_per_class: int = 300, n_nodes: int = 100):
        super().__init__()
        self.data_list = []

        generators = [
            (generate_watts_strogatz, 0),
            (generate_barabasi_albert, 1),
            (generate_random_regular, 2),
        ]

        for gen, label in generators:
            for _ in range(n_graphs_per_class):
                G = gen(n_nodes)
                self.data_list.append(nx_to_pyg(G, label))

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]


# ── Train / val / test split ──────────────────────────────────────────────────

def split_dataset(dataset, train=0.70, val=0.15, seed=42):
    """
    Returns three index-based subsets: train, val, test.
    The split is reproducible and preserves the per-class distribution by
    shuffling each class block independently before slicing.
    """
    rng = random.Random(seed)
    labels = [int(dataset[i].y.item()) for i in range(len(dataset))]
    per_class_indices = {}
    for idx, label in enumerate(labels):
        per_class_indices.setdefault(label, []).append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for label in sorted(per_class_indices):
        indices = per_class_indices[label]
        rng.shuffle(indices)

        n_total = len(indices)
        n_train = int(n_total * train)
        n_val = int(n_total * val)

        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train:n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return (
        [dataset[i] for i in train_idx],
        [dataset[i] for i in val_idx],
        [dataset[i] for i in test_idx],
    )
