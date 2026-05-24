"""
realworld_fingerprint.py
-------------------------
Takes 6 famous real-world networks and asks: which generative model does
each one most resemble — Watts-Strogatz, Barabási-Albert, or Random Regular?

We run each network through the trained GIN classifier (Tier 3) and read
the softmax probabilities as a "structural fingerprint".

Networks used
-------------
  Karate Club       — Zachary's social network (34 nodes)
  Les Misérables    — character co-occurrence (77 nodes)
  Florentine Fam.   — Renaissance Florence social ties (15 nodes)
  Petersen          — famous 3-regular mathematical graph (10 nodes)
  Dodecahedral      — 3-regular polyhedron graph (20 nodes)
  Icosahedral       — 5-regular polyhedron graph (12 nodes)

Expected intuition
------------------
  - Petersen / Dodecahedral / Icosahedral are all regular → strong RR signal
  - Karate Club / Les Misérables have hubs             → strong BA signal
  - Florentine Families is sparse and clustered        → WS or BA

Outputs
-------
  results/extras/fingerprint/
    fingerprint_panel.png    — network drawings + confidence bars side-by-side
    confidence_heatmap.png   — probability matrix (networks × classes)
"""

import os
import sys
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

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "extras", "fingerprint")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES = [GRAPH_TYPES[i] for i in range(3)]
COLORS      = ["#4C72B0", "#DD8452", "#55A868"]
DEVICE      = torch.device("cpu")


# ── Real-world networks ───────────────────────────────────────────────────────

def get_networks():
    return {
        "Karate Club\n(social, 34n)":        nx.karate_club_graph(),
        "Les Misérables\n(literary, 77n)":   nx.les_miserables_graph(),
        "Florentine Fam.\n(historical, 15n)": nx.florentine_families_graph(),
        "Petersen\n(3-regular, 10n)":         nx.petersen_graph(),
        "Dodecahedral\n(3-regular, 20n)":     nx.dodecahedral_graph(),
        "Icosahedral\n(5-regular, 12n)":      nx.icosahedral_graph(),
    }


def preprocess(G):
    """Ensure simple, undirected, connected graph."""
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_proba(model, G):
    feats      = compute_node_features(G)
    x          = torch.from_numpy(feats)
    import numpy as np
    from torch_geometric.data import Data
    A          = nx.adjacency_matrix(G).tocoo()
    edge_index = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    batch      = torch.zeros(G.number_of_nodes(), dtype=torch.long)
    logits     = model(x, edge_index, batch)
    probs      = torch.softmax(logits, dim=1).squeeze().numpy()
    return probs


# ── Visualisation ─────────────────────────────────────────────────────────────

def draw_panel(results):
    """
    One row per network.
    Left column  : graph drawing.
    Right column : horizontal confidence bars (WS / BA / RR).
    """
    n        = len(results)
    fig      = plt.figure(figsize=(14, 3.2 * n))
    outer_gs = gridspec.GridSpec(n, 2, figure=fig,
                                  width_ratios=[1, 1.2], hspace=0.5, wspace=0.3)

    for row, (name, info) in enumerate(results.items()):
        G     = info["G"]
        probs = info["probs"]
        pred  = info["pred"]

        # ── Graph drawing ──────────────────────────────────────────────────
        ax_graph = fig.add_subplot(outer_gs[row, 0])
        try:
            pos = nx.kamada_kawai_layout(G)
        except Exception:
            pos = nx.spring_layout(G, seed=42)

        nx.draw_networkx(
            G, pos, ax=ax_graph,
            node_size=60, node_color="#4C72B0",
            edge_color="gray", alpha=0.85,
            with_labels=False, width=0.8,
        )
        short_name = name.split("\n")[0]
        ax_graph.set_title(f"{short_name}", fontsize=11, fontweight="bold")
        ax_graph.axis("off")

        # ── Confidence bars ────────────────────────────────────────────────
        ax_bars = fig.add_subplot(outer_gs[row, 1])
        y_pos   = np.arange(len(CLASS_NAMES))
        bars    = ax_bars.barh(y_pos, probs, color=COLORS, edgecolor="white",
                               height=0.55)

        ax_bars.set_yticks(y_pos)
        ax_bars.set_yticklabels(CLASS_NAMES, fontsize=10)
        ax_bars.set_xlim(0, 1.05)
        ax_bars.set_xlabel("Probability", fontsize=9)
        ax_bars.set_title(f"Prediction: {pred}", fontsize=10,
                          color=COLORS[CLASS_NAMES.index(pred)])

        for bar, prob in zip(bars, probs):
            ax_bars.text(min(prob + 0.02, 0.98), bar.get_y() + bar.get_height() / 2,
                         f"{prob:.2f}", va="center", fontsize=9)
        ax_bars.axvline(0.33, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
        ax_bars.grid(axis="x", alpha=0.2)
        ax_bars.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Real-World Network Fingerprinting  (GIN Classifier — Tier 3)",
                 fontsize=13, fontweight="bold", y=1.005)
    path = os.path.join(RESULTS_DIR, "fingerprint_panel.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def draw_heatmap(results):
    """Probability matrix: rows = networks, columns = graph types."""
    import matplotlib.colors as mcolors

    names      = [n.split("\n")[0] for n in results]
    prob_matrix = np.array([info["probs"] for info in results.values()])

    fig, ax = plt.subplots(figsize=(7, 0.7 * len(names) + 1.5))
    im      = ax.imshow(prob_matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_title("Structural Fingerprint — Softmax Probabilities", fontsize=12,
                 fontweight="bold", pad=12)

    for i in range(len(names)):
        for j in range(len(CLASS_NAMES)):
            val      = prob_matrix[i, j]
            txt_col  = "white" if val > 0.65 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color=txt_col, fontweight="bold")

    plt.colorbar(im, ax=ax, shrink=0.7, label="Probability")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confidence_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Real-World Network Fingerprinting")
    print("=" * 60)

    # Load GIN (best model from Tier 3)
    print("\n[1/3] Loading trained GIN model ...")
    model = build_model("GIN", IN_CHANNELS).to(DEVICE)
    model.load_state_dict(
        torch.load(os.path.join(WEIGHTS_DIR, "weights_GIN.pt"), map_location=DEVICE)
    )
    model.eval()

    # Run each network through the classifier
    print("\n[2/3] Classifying real-world networks ...")
    print(f"  {'Network':<28} {'Nodes':>5} {'Edges':>5}  {'Prediction':<22}  {'Probabilities (WS / BA / RR)'}")
    print("  " + "-" * 85)

    networks = get_networks()
    results  = {}

    for name, raw_G in networks.items():
        G      = preprocess(raw_G)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = predict_proba(model, G)
        pred   = CLASS_NAMES[int(np.argmax(probs))]
        short  = name.split("\n")[0]
        print(f"  {short:<28} {G.number_of_nodes():>5} {G.number_of_edges():>5}  "
              f"{pred:<22}  {probs[0]:.3f} / {probs[1]:.3f} / {probs[2]:.3f}")
        results[name] = {"G": G, "probs": probs, "pred": pred}

    # Produce figures
    print("\n[3/3] Generating figures ...")
    draw_panel(results)
    draw_heatmap(results)
    print("\nDone.")


if __name__ == "__main__":
    main()
