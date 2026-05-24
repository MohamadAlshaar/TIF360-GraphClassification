"""
simulate_graphs.py
------------------
Generators for the three graph types used throughout this project.

Each function returns a NetworkX graph (and optionally its generative
parameters when with_label=True).

Graph types
-----------
- Watts-Strogatz  : small-world  (high clustering, short paths)
- Barabasi-Albert : scale-free   (few hubs, many low-degree nodes)
- Random Regular  : every node has the exact same degree
"""

import random
import networkx as nx


# ── Watts-Strogatz ────────────────────────────────────────────────────────────

def generate_watts_strogatz(n_nodes, with_label=False):
    """
    Parameters sampled randomly:
      k : number of nearest neighbours to connect (even integer in {4, 6, 8})
      p : rewiring probability in [0, 1]

    Returns
    -------
    G               if with_label=False
    G, p, k         if with_label=True   (p is the regression target)
    """
    k = random.choice([4, 6, 8])
    p = random.uniform(0.0, 1.0)
    G = nx.watts_strogatz_graph(n=n_nodes, k=k, p=p)

    if with_label:
        return G, p, k
    return G


# ── Barabasi-Albert ───────────────────────────────────────────────────────────

def generate_barabasi_albert(n_nodes, with_label=False):
    """
    Parameters sampled randomly:
      m : edges attached from each new node to existing nodes (int in [1, 5])

    Returns
    -------
    G          if with_label=False
    G, m       if with_label=True
    """
    m = random.randint(1, 5)
    G = nx.barabasi_albert_graph(n=n_nodes, m=m)

    if with_label:
        return G, m
    return G


# ── Random Regular ────────────────────────────────────────────────────────────

def generate_random_regular(n_nodes, with_label=False):
    """
    Parameters sampled randomly:
      d : degree of every node (int in [2, min(10, n_nodes-1)])
          adjusted so that d * n_nodes is even (required by networkx)

    Returns
    -------
    G          if with_label=False
    G, d       if with_label=True
    """
    d = random.randint(2, min(10, n_nodes - 1))
    if (d * n_nodes) % 2 != 0:
        d = d + 1 if d + 1 < n_nodes else d - 1

    G = nx.random_regular_graph(d=d, n=n_nodes)

    if with_label:
        return G, d
    return G


# ── Class labels ──────────────────────────────────────────────────────────────

GRAPH_TYPES = {
    0: "Watts-Strogatz",
    1: "Barabasi-Albert",
    2: "Random-Regular",
}
