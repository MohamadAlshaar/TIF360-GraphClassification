"""
parameter_interpolation.py
---------------------------
Discovers the GIN's decision boundaries by smoothly interpolating between
pairs of graph types and tracking how classification confidence shifts.

Why the naive p-sweep doesn't work
-----------------------------------
  The WS training set already covers p ∈ [0, 1], so the model has seen
  WS graphs at ALL rewiring rates. Sweeping p within WS just confirms the
  model is robustly correct — it never needs to "flip" because it never
  leaves the training distribution.

  To find a genuine decision boundary we need graphs that are truly
  ambiguous — structurally between two different types.

The experiment: pairwise hybrid interpolation
----------------------------------------------
  For each pair (Type A, Type B) and mixing coefficient α ∈ [0, 1]:

    1. Generate a Type-A graph  G_A  and a Type-B graph  G_B
       (same n=100 nodes, matched edge density)
    2. Build a hybrid graph H(α):
         • edges in BOTH   G_A and G_B  → always included
         • edges only in   G_A          → included with probability (1 − α)
         • edges only in   G_B          → included with probability α
    3. Classify H(α) with the trained GIN
    4. Average over 40 independent graph pairs per α

  As α goes 0 → 1, H transitions from a pure Type-A graph to a pure
  Type-B graph, and the confidence curves show exactly where the model
  crosses its decision boundary.

Three interpolation paths
--------------------------
  WS  →  BA      (small-world  →  scale-free)
  WS  →  RR      (small-world  →  regular)
  BA  →  RR      (scale-free   →  regular)

Outputs
-------
  results/extras/interpolation/
    decision_boundaries.png   — 3-panel confidence ribbons, one per path
    graph_gallery.png         — hybrid graphs at α = 0, 0.25, 0.5, 0.75, 1.0
                                for the WS → BA path
"""

import os
import sys
import random
import warnings
import numpy as np
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tier3_advanced.dataset import compute_node_features, IN_CHANNELS
from tier3_advanced.models  import build_model
from data.simulate_graphs   import GRAPH_TYPES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "extras", "interpolation")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES  = [GRAPH_TYPES[i] for i in range(3)]   # WS, BA, RR
CLASS_COLORS = ["#4C72B0", "#DD8452", "#55A868"]
DEVICE       = torch.device("cpu")

N_NODES          = 100
N_PAIRS_PER_ALPHA = 40
ALPHA_VALUES      = np.linspace(0.0, 1.0, 41)


# ── Graph generators (matched density) ───────────────────────────────────────

def gen_ws(): return nx.watts_strogatz_graph(N_NODES, k=6, p=0.2)
def gen_ba(): return nx.barabasi_albert_graph(N_NODES, m=3)
def gen_rr(): return nx.random_regular_graph(d=6, n=N_NODES)


PATHS = [
    ("WS → BA",   gen_ws, gen_ba,  0, 1),
    ("WS → RR",   gen_ws, gen_rr,  0, 2),
    ("BA → RR",   gen_ba, gen_rr,  1, 2),
]


# ── Hybrid graph construction ─────────────────────────────────────────────────

def make_hybrid(G_a: nx.Graph, G_b: nx.Graph, alpha: float) -> nx.Graph:
    """
    Interpolate edge sets:
      alpha=0  →  pure G_a
      alpha=1  →  pure G_b

    Edges in both graphs are always kept.
    Edges exclusive to G_a are kept with prob (1 - alpha).
    Edges exclusive to G_b are kept with prob alpha.
    """
    def edge_set(G):
        return {frozenset(e) for e in G.edges()}

    if set(G_a.nodes()) != set(G_b.nodes()):
        raise ValueError("Hybrid interpolation requires both graphs to share the same node set.")

    ea = edge_set(G_a)
    eb = edge_set(G_b)

    H = nx.Graph()
    H.add_nodes_from(G_a.nodes())

    for e in ea & eb:                          # both: always keep
        u, v = list(e)
        H.add_edge(u, v)
    for e in ea - eb:                          # A-only: keep with (1-α)
        if random.random() > alpha:
            u, v = list(e); H.add_edge(u, v)
    for e in eb - ea:                          # B-only: keep with α
        if random.random() < alpha:
            u, v = list(e); H.add_edge(u, v)

    return H


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def classify(model, G: nx.Graph) -> np.ndarray:
    feats      = compute_node_features(G)
    x          = torch.from_numpy(feats)
    A          = nx.adjacency_matrix(G).tocoo()
    edge_index = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    batch      = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    logits     = model(x, edge_index, batch)
    return torch.softmax(logits, dim=1).squeeze().numpy()


# ── Sweep one interpolation path ──────────────────────────────────────────────

def sweep_path(model, gen_a, gen_b, label):
    mean_p = np.zeros((len(ALPHA_VALUES), 3))
    std_p  = np.zeros((len(ALPHA_VALUES), 3))

    for i, alpha in enumerate(ALPHA_VALUES):
        probs_all = []
        for _ in range(N_PAIRS_PER_ALPHA):
            G_a  = gen_a()
            G_b  = gen_b()
            H    = make_hybrid(G_a, G_b, alpha)
            if H.number_of_edges() == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probs_all.append(classify(model, H))

        if probs_all:
            mean_p[i] = np.mean(probs_all, axis=0)
            std_p[i]  = np.std(probs_all,  axis=0)

    # Print progress
    dom_0    = CLASS_NAMES[int(np.argmax(mean_p[0]))]
    dom_last = CLASS_NAMES[int(np.argmax(mean_p[-1]))]
    flip_idx = next((i for i in range(1, len(ALPHA_VALUES))
                     if np.argmax(mean_p[i]) != np.argmax(mean_p[i-1])), None)
    flip_alpha = f"{ALPHA_VALUES[flip_idx]:.2f}" if flip_idx else "no flip"
    print(f"    {label:12s}  α=0→{dom_0}  |  α=1→{dom_last}  |  "
          f"boundary≈{flip_alpha}")
    return mean_p, std_p


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_decision_boundaries(all_results):
    """3-panel figure, one panel per interpolation path."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, (label, _, _, cls_a, cls_b), (mean_p, std_p) in \
            zip(axes, PATHS, all_results):

        # Shade background by dominant region
        dominant = np.argmax(mean_p, axis=1)
        region_colors = {0: "#4C72B015", 1: "#DD845215", 2: "#55A86815"}
        prev = 0
        for i in range(1, len(ALPHA_VALUES) + 1):
            if i == len(ALPHA_VALUES) or dominant[i] != dominant[i - 1]:
                ax.axvspan(ALPHA_VALUES[prev], ALPHA_VALUES[i - 1],
                           facecolor=region_colors[dominant[prev]], linewidth=0)
                if i < len(ALPHA_VALUES):
                    ax.axvline(ALPHA_VALUES[i], color="gray",
                               linestyle="--", linewidth=1.2, alpha=0.7)
                    ax.text(ALPHA_VALUES[i], 1.04,
                            f"α={ALPHA_VALUES[i]:.2f}",
                            ha="center", fontsize=7.5, color="gray")
                prev = i

        # Confidence ribbons
        for j, (cls, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
            ax.plot(ALPHA_VALUES, mean_p[:, j], color=col,
                    linewidth=2.5, label=cls)
            ax.fill_between(ALPHA_VALUES,
                            mean_p[:, j] - std_p[:, j],
                            mean_p[:, j] + std_p[:, j],
                            color=col, alpha=0.15)

        # Axis labels
        type_a = label.split(" → ")[0]
        type_b = label.split(" → ")[1]
        ax.set_xlabel(f"← pure {type_a}            pure {type_b} →",
                      fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("Classification Probability", fontsize=11)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 1.12)
        ax.legend(fontsize=8, loc="center")
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "GIN Decision Boundaries — Pairwise Graph Type Interpolation\n"
        f"(n={N_NODES} nodes, {N_PAIRS_PER_ALPHA} graph pairs per α value)",
        fontsize=13, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "decision_boundaries.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def plot_gallery(model):
    """
    WS → BA interpolation gallery.
    5 hybrid graphs at α = 0, 0.25, 0.5, 0.75, 1.0.
    """
    alphas  = [0.0, 0.25, 0.5, 0.75, 1.0]
    a_labels = ["α=0.00\n(pure WS)", "α=0.25", "α=0.50\n(hybrid)",
                 "α=0.75", "α=1.00\n(pure BA)"]

    # Use a small graph for clear visualisation
    n_gal = 30
    G_ws  = nx.watts_strogatz_graph(n_gal, k=4, p=0.2)
    G_ba  = nx.barabasi_albert_graph(n_gal, m=2)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    for ax, alpha, lbl in zip(axes, alphas, a_labels):
        H = make_hybrid(G_ws, G_ba, alpha)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = classify(model, H)
        pred_idx = int(np.argmax(probs))

        pos = nx.spring_layout(H, seed=42)
        # Node colour = degree (shows hub emergence as α → 1)
        degrees    = np.array([H.degree(v) for v in H.nodes()])
        node_color = degrees / (degrees.max() + 1e-8)

        nx.draw_networkx(
            H, pos, ax=ax,
            node_size=80,
            node_color=node_color, cmap="plasma",
            edge_color="gray", alpha=0.85,
            with_labels=False, width=0.9
        )
        pred_cls = CLASS_NAMES[pred_idx]
        pred_col = CLASS_COLORS[pred_idx]
        ax.set_title(
            f"{lbl}\n→ {pred_cls}  ({probs[pred_idx]:.2f})",
            fontsize=9, color=pred_col, fontweight="bold"
        )
        ax.axis("off")

    fig.suptitle(
        "WS → BA Hybrid Graphs  (node colour = normalised degree)\n"
        "Hub structure emerges as α increases",
        fontsize=12, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "graph_gallery.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print("=" * 60)
    print("Decision Boundary — Pairwise Graph Type Interpolation")
    print("=" * 60)

    print("\n[1/3] Loading trained GIN model ...")
    model = build_model("GIN", IN_CHANNELS).to(DEVICE)
    model.load_state_dict(
        torch.load(os.path.join(WEIGHTS_DIR, "weights_GIN.pt"),
                   map_location=DEVICE)
    )
    model.eval()

    print(f"\n[2/3] Sweeping {len(ALPHA_VALUES)} α values "
          f"× {N_PAIRS_PER_ALPHA} graph pairs × 3 paths ...")
    all_results = []
    for label, gen_a, gen_b, cls_a, cls_b in PATHS:
        print(f"\n  Path: {label}")
        mean_p, std_p = sweep_path(model, gen_a, gen_b, label)
        all_results.append((mean_p, std_p))

    print("\n[3/3] Generating figures ...")
    plot_decision_boundaries(all_results)
    plot_gallery(model)

    print("\nDone.")


if __name__ == "__main__":
    main()
