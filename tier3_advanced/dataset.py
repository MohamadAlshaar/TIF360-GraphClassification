"""
dataset.py  (Tier 3 — Advanced GNN)
-------------------------------------
Extends the Tier 2 dataset with richer per-node features.

Node feature vector (4 values per node)
----------------------------------------
  0  degree            normalised by max degree in the graph
  1  clustering        local clustering coefficient  ∈ [0, 1]
  2  triangles         number of triangles the node participates in,
                       normalised by max in the graph
  3  core_number       k-core decomposition value, normalised by max

Why richer features?
  - clustering  directly encodes WS's defining property (high clustering)
  - triangles   correlated with clustering but adds magnitude information
  - core_number captures hub depth; BA hubs have high core numbers

The dataset also supports returning the raw graph embedding from a trained
model (used in analysis.py for t-SNE visualisation).
"""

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
    GRAPH_TYPES,
)


# ── Feature extraction ────────────────────────────────────────────────────────

def compute_node_features(G: nx.Graph) -> np.ndarray:
    """
    Returns an array of shape [n_nodes, 4] with normalised structural features.
    """
    n = G.number_of_nodes()

    degrees     = np.array([G.degree(v)                        for v in G.nodes()], dtype=np.float32)
    clustering  = np.array([nx.clustering(G, v)                for v in G.nodes()], dtype=np.float32)
    triangles   = np.array([nx.triangles(G, v)                 for v in G.nodes()], dtype=np.float32)
    core_nums   = np.array([nx.core_number(G)[v]               for v in G.nodes()], dtype=np.float32)

    def safe_norm(arr):
        m = arr.max()
        return arr / m if m > 0 else arr

    return np.stack([
        safe_norm(degrees),
        clustering,          # already in [0,1]
        safe_norm(triangles),
        safe_norm(core_nums),
    ], axis=1)               # shape [n_nodes, 4]


# ── Single graph → PyG Data ───────────────────────────────────────────────────

def nx_to_pyg(G: nx.Graph, label: int) -> Data:
    feats = compute_node_features(G)
    x     = torch.from_numpy(feats)

    A          = nx.adjacency_matrix(G).tocoo()
    edge_index = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=torch.tensor(label))


# ── Dataset ───────────────────────────────────────────────────────────────────

class RichGraphDataset(Dataset):
    """
    Graph-type classification dataset with 4-dimensional node features.

    Parameters
    ----------
    n_graphs_per_class : int   (default 300)
    n_nodes            : int   (default 100)
    """

    def __init__(self, n_graphs_per_class: int = 300, n_nodes: int = 100):
        super().__init__()
        self.data_list = []

        generators = [
            (generate_watts_strogatz, 0),
            (generate_barabasi_albert, 1),
            (generate_random_regular, 2),
        ]

        print("  Building rich-feature dataset ...")
        for gen, label in generators:
            class_name = GRAPH_TYPES[label]
            print(f"    {n_graphs_per_class} × {class_name}")
            for _ in range(n_graphs_per_class):
                G = gen(n_nodes)
                self.data_list.append(nx_to_pyg(G, label))

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]


# ── Split ─────────────────────────────────────────────────────────────────────

def split_dataset(dataset, train=0.70, val=0.15, seed=42):
    torch.manual_seed(seed)
    indices = torch.randperm(len(dataset)).tolist()
    n_train = int(len(dataset) * train)
    n_val   = int(len(dataset) * val)
    return (
        [dataset[i] for i in indices[:n_train]],
        [dataset[i] for i in indices[n_train : n_train + n_val]],
        [dataset[i] for i in indices[n_train + n_val :]],
    )


IN_CHANNELS = 4   # exported so models.py can import it
