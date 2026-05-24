"""
extract_features.py
-------------------
Converts a raw NetworkX graph into a fixed-length feature vector made up of
hand-crafted structural statistics.

Why hand-crafted features?
  Different graph types leave very distinct statistical fingerprints:
  - Random Regular  → degree variance = 0  (every node has the same degree)
  - Barabasi-Albert → high degree skewness (a few hubs dominate)
  - Watts-Strogatz  → high clustering coefficient relative to path length

Feature vector (9 values)
--------------------------
  0  mean_degree
  1  std_degree          standard deviation of the degree sequence
  2  skew_degree         skewness  (captures BA's long tail)
  3  kurt_degree         excess kurtosis (captures heavy-tailed hubs)
  4  density             fraction of possible edges that exist
  5  avg_clustering      mean local clustering coefficient
  6  transitivity        global clustering (triangles / triads)
  7  avg_path_length     average shortest path (only on largest component)
  8  diameter            longest shortest path (on largest component)
"""

import warnings
import numpy as np
import networkx as nx
from scipy.stats import skew, kurtosis

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.simulate_graphs import (
    generate_watts_strogatz,
    generate_barabasi_albert,
    generate_random_regular,
    GRAPH_TYPES,
)


# ── Single-graph feature extraction ──────────────────────────────────────────

def extract_features(G: nx.Graph) -> np.ndarray:
    """
    Parameters
    ----------
    G : networkx.Graph

    Returns
    -------
    np.ndarray of shape (9,)
    """
    degrees = np.array([d for _, d in G.degree()], dtype=float)

    mean_deg  = degrees.mean()
    std_deg   = degrees.std()
    # skew/kurtosis are undefined when all degrees are identical (e.g. Random Regular)
    # → default to 0.0 in that case
    skew_deg  = float(skew(degrees))  if std_deg > 0 else 0.0
    kurt_deg  = float(kurtosis(degrees)) if std_deg > 0 else 0.0

    density   = nx.density(G)
    avg_clust = nx.average_clustering(G)
    transit   = nx.transitivity(G)

    # Path-based features require a connected graph; use the largest component
    largest_cc = G.subgraph(max(nx.connected_components(G), key=len))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        avg_path = nx.average_shortest_path_length(largest_cc)
        diameter = nx.diameter(largest_cc)

    return np.array([
        mean_deg,
        std_deg,
        skew_deg,
        kurt_deg,
        density,
        avg_clust,
        transit,
        avg_path,
        diameter,
    ], dtype=float)


FEATURE_NAMES = [
    "mean_degree",
    "std_degree",
    "skew_degree",
    "kurt_degree",
    "density",
    "avg_clustering",
    "transitivity",
    "avg_path_length",
    "diameter",
]


# ── Dataset builder ───────────────────────────────────────────────────────────

def build_dataset(n_graphs_per_class: int = 200, n_nodes: int = 100):
    """
    Generates graphs from all three classes and returns (X, y).

    Parameters
    ----------
    n_graphs_per_class : int   number of graphs per class
    n_nodes            : int   number of nodes in every graph

    Returns
    -------
    X : np.ndarray of shape (3 * n_graphs_per_class, 9)
    y : np.ndarray of shape (3 * n_graphs_per_class,)   integer class labels
        0 = Watts-Strogatz
        1 = Barabasi-Albert
        2 = Random-Regular
    """
    generators = [
        generate_watts_strogatz,
        generate_barabasi_albert,
        generate_random_regular,
    ]

    X_rows, y_rows = [], []

    for label, gen in enumerate(generators):
        class_name = GRAPH_TYPES[label]
        print(f"  Generating {n_graphs_per_class} × {class_name} graphs ...")
        for _ in range(n_graphs_per_class):
            G = gen(n_nodes)
            X_rows.append(extract_features(G))
            y_rows.append(label)

    X = np.vstack(X_rows)
    y = np.array(y_rows, dtype=int)
    return X, y
