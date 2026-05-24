"""
poster_plots.py
----------------
Generates all six publication-quality figures for the poster and report.

Figures produced  (saved to results/poster_report/)
----------------------------------------------------
  1_dataset_overview.png    — network drawings + degree distributions
  2_radar_chart.png         — structural fingerprint per graph type
  3_tsne_improved.png       — t-SNE with convex hulls + centroids
  4_all_models_bar.png      — accuracy across every model (Tier 1-2-3)
  5_feature_violins.png     — per-feature distributions split by class
  6_feature_heatmap.png     — mean feature value matrix (classes × features)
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
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.simulate_graphs          import (generate_watts_strogatz,
                                            generate_barabasi_albert,
                                            generate_random_regular, GRAPH_TYPES)
from tier1_classical.extract_features import extract_features, FEATURE_NAMES
from tier3_advanced.dataset           import RichGraphDataset, split_dataset, IN_CHANNELS
from tier3_advanced.models            import build_model
try:
    from pygsp import graphs as pygsp_graphs
except ImportError:
    pygsp_graphs = None

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "poster_report")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
T1_DIR      = os.path.join(os.path.dirname(__file__), "..", "results", "tier1")
T2_DIR      = os.path.join(os.path.dirname(__file__), "..", "results", "tier2")
T3_DIR      = os.path.join(os.path.dirname(__file__), "..", "results", "tier3")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Shared constants ──────────────────────────────────────────────────────────
CLASS_NAMES  = [GRAPH_TYPES[i] for i in range(3)]
CLASS_COLORS = ["#4C72B0", "#DD8452", "#55A868"]
GENERATORS   = [generate_watts_strogatz, generate_barabasi_albert, generate_random_regular]
N_NODES      = 100

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         False,
    "figure.dpi":        150,
})


# ─────────────────────────────────────────────────────────────────────────────
# SHARED DATA (computed once, reused across figures)
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_data(n_per_class=100):
    """
    Returns X [3*n, 9] and y [3*n] from clean graphs.
    Also returns raw_features: list of (n_per_class, 9) arrays, one per class.
    """
    raw = []
    labels = []
    for cls_idx, gen in enumerate(GENERATORS):
        class_feats = []
        for _ in range(n_per_class):
            G = gen(N_NODES)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                class_feats.append(extract_features(G))
        raw.append(np.array(class_feats))
        labels.extend([cls_idx] * n_per_class)
    X = np.vstack(raw)
    X = np.nan_to_num(X, nan=0.0)
    y = np.array(labels)
    return X, y, raw


def build_tsne_embeddings(model, n_per_class=200):
    """Extract GIN graph embeddings and run t-SNE."""
    print("  Building embedding dataset ...")
    dataset = RichGraphDataset(n_graphs_per_class=n_per_class, n_nodes=N_NODES)
    from torch_geometric.loader import DataLoader
    loader = DataLoader(list(dataset), batch_size=32)

    embs, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            e = model.embed(batch.x, batch.edge_index, batch.batch)
            embs.append(e.numpy())
            labels.extend(batch.y.tolist())
    embs   = np.vstack(embs)
    labels = np.array(labels)

    print("  Running t-SNE ...")
    proj = TSNE(n_components=2, perplexity=40, random_state=42,
                max_iter=1000).fit_transform(embs)
    return proj, labels


def read_accuracies():
    """Parse saved results_summary.txt files from all tiers."""
    def parse(path):
        results = {}
        try:
            with open(path) as f:
                for line in f:
                    if "accuracy=" in line:
                        name = line.split("accuracy=")[0].strip()
                        acc  = float(line.split("accuracy=")[1].split()[0])
                        results[name] = acc
        except FileNotFoundError:
            pass
        return results

    tier1 = parse(os.path.join(T1_DIR, "results_summary.txt"))
    tier2 = parse(os.path.join(T2_DIR, "results_summary.txt"))
    tier3 = parse(os.path.join(T3_DIR, "results_summary.txt"))
    return tier1, tier2, tier3


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Dataset Overview
# ─────────────────────────────────────────────────────────────────────────────

def fig1_dataset_overview():
    print("\n[1/6] Dataset overview ...")
    N_DRAW     = 30
    N_DEGREE   = 80    # graphs per class for degree distribution

    # Example graphs (hand-picked parameters for visual clarity)
    example_graphs = [
        nx.watts_strogatz_graph(N_DRAW, k=4,  p=0.1),
        nx.barabasi_albert_graph(N_DRAW, m=2),
        nx.random_regular_graph(d=4, n=N_DRAW),
    ]
    if pygsp_graphs is not None:
        ws_layout = dict(zip(range(N_DRAW), pygsp_graphs.Ring(N=N_DRAW).coords))
    else:
        ws_layout = nx.circular_layout(example_graphs[0])

    layouts = [
        ws_layout,
        nx.spring_layout(example_graphs[1], seed=1),
        nx.circular_layout(example_graphs[2]),
    ]

    # Pooled degree sequences
    degree_seqs = []
    for gen in GENERATORS:
        degs = []
        for _ in range(N_DEGREE):
            G = gen(N_NODES)
            degs.extend([d for _, d in G.degree()])
        degree_seqs.append(np.array(degs))

    fig = plt.figure(figsize=(15, 7))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25,
                             height_ratios=[1.3, 1])

    subtitles = ["Watts-Strogatz\n(small-world)",
                 "Barabási-Albert\n(scale-free)",
                 "Random Regular"]

    for col, (G, pos, degs, title, color) in enumerate(
            zip(example_graphs, layouts, degree_seqs, subtitles, CLASS_COLORS)):

        # ── Network drawing ────────────────────────────────────────────────
        ax_g = fig.add_subplot(gs[0, col])
        nx.draw_networkx(G, pos, ax=ax_g,
                         node_size=120, node_color=color,
                         edge_color="#aaaaaa", width=1.0,
                         with_labels=False, alpha=0.9)
        ax_g.set_title(title, fontsize=13, fontweight="bold", color=color, pad=8)
        ax_g.axis("off")

        # ── Degree distribution ────────────────────────────────────────────
        ax_d = fig.add_subplot(gs[1, col])
        unique, counts = np.unique(degs, return_counts=True)
        ax_d.bar(unique, counts / counts.sum(), color=color,
                 alpha=0.75, edgecolor="white", width=0.7)
        ax_d.set_xlabel("Degree", fontsize=10)
        if col == 0:
            ax_d.set_ylabel("Fraction of nodes", fontsize=10)
        ax_d.set_title("Degree distribution", fontsize=10, color="#444444")
        ax_d.tick_params(labelsize=9)
        ax_d.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Graph Types Used in This Project",
                 fontsize=15, fontweight="bold", y=1.01)
    out = os.path.join(RESULTS_DIR, "1_dataset_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Radar Chart
# ─────────────────────────────────────────────────────────────────────────────

def fig2_radar_chart(raw_features):
    print("\n[2/6] Radar chart ...")

    # Select 6 clean features for the radar (skip skew/kurt — too noisy on radar)
    RADAR_IDX   = [0, 1, 4, 5, 6, 7]   # mean_deg, std_deg, density, clustering, transit, apl
    RADAR_LABELS = ["Mean\ndegree", "Degree\nstd", "Density",
                    "Clustering", "Transitivity", "Avg path\nlength"]

    class_means = np.array([
        raw_features[cls][:, RADAR_IDX].mean(axis=0)
        for cls in range(3)
    ])

    # Min-max normalise per feature axis
    feat_min = class_means.min(axis=0)
    feat_max = class_means.max(axis=0)
    norm     = (class_means - feat_min) / (feat_max - feat_min + 1e-8)

    n_feat  = len(RADAR_IDX)
    angles  = np.linspace(0, 2 * np.pi, n_feat, endpoint=False)
    angles  = np.concatenate([angles, [angles[0]]])

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for cls, (col, name) in enumerate(zip(CLASS_COLORS, CLASS_NAMES)):
        vals = np.concatenate([norm[cls], [norm[cls][0]]])
        ax.plot(angles, vals, color=col, linewidth=2.5, label=name)
        ax.fill(angles, vals, color=col, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(RADAR_LABELS, fontsize=11)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="gray")
    ax.set_ylim(0, 1.05)
    ax.spines["polar"].set_color("#dddddd")
    ax.grid(color="#dddddd", linewidth=0.8)

    legend = ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
                       fontsize=11, framealpha=0.9)
    ax.set_title("Structural Fingerprint per Graph Type\n(normalised mean values)",
                 fontsize=13, fontweight="bold", pad=20)

    out = os.path.join(RESULTS_DIR, "2_radar_chart.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Improved t-SNE
# ─────────────────────────────────────────────────────────────────────────────

def fig3_tsne(proj, labels):
    print("\n[3/6] Improved t-SNE ...")

    fig, ax = plt.subplots(figsize=(8, 7))

    for cls, (col, name) in enumerate(zip(CLASS_COLORS, CLASS_NAMES)):
        mask = labels == cls
        pts  = proj[mask]

        # Scatter
        ax.scatter(pts[:, 0], pts[:, 1], c=col, s=22, alpha=0.65,
                   edgecolors="none", zorder=3, label=name)

        # Convex hull
        if len(pts) >= 4:
            try:
                hull = ConvexHull(pts)
                verts = np.append(hull.vertices, hull.vertices[0])
                ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1],
                        color=col, alpha=0.08, zorder=1)
                ax.plot(pts[verts, 0], pts[verts, 1],
                        color=col, linewidth=1.8, alpha=0.6, zorder=2)
            except Exception:
                pass

        # Centroid label
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        ax.text(cx, cy, name.replace("-", "-\n"), ha="center", va="center",
                fontsize=10, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=col, alpha=0.85, lw=1.2), zorder=4)

    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["left", "bottom", "top", "right"]].set_visible(False)
    ax.set_title("Learned Graph Embeddings — GIN (Tier 3)\n"
                 "t-SNE projection with convex hulls",
                 fontsize=13, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(color=c, label=n)
        for c, n in zip(CLASS_COLORS, CLASS_NAMES)
    ], fontsize=10, loc="lower right", framealpha=0.9)

    out = os.path.join(RESULTS_DIR, "3_tsne_improved.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — All-Models Accuracy Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

def fig4_all_models_bar():
    print("\n[4/6] All-models bar chart ...")

    tier1, tier2, tier3 = read_accuracies()

    # Build ordered list: (display_name, accuracy, tier)
    entries = []
    tier_map = {
        "Logistic Regression": (tier1, 1, "Logistic\nRegression"),
        "Random Forest":       (tier1, 1, "Random\nForest"),
        "SVM (RBF)":           (tier1, 1, "SVM\n(RBF)"),
    }
    for key, (d, tier, label) in tier_map.items():
        if key in d:
            entries.append((label, d[key], tier))

    for key, label in [("GCN", "GCN"), ("GraphSAGE", "GraphSAGE"), ("GAT", "GAT")]:
        if key in tier2:
            entries.append((label + "\n(Tier 2)", tier2[key], 2))

    for key, label in [("GCN", "GCN"), ("GraphSAGE", "GraphSAGE"), ("GAT", "GAT"), ("GIN", "GIN")]:
        if key in tier3:
            entries.append((label + "\n(Tier 3)", tier3[key], 3))

    if not entries:
        print("  No summary files found — skipping.")
        return

    names    = [e[0] for e in entries]
    accs     = [e[1] for e in entries]
    tiers    = [e[2] for e in entries]
    tier_colors = {1: "#4C72B0", 2: "#DD8452", 3: "#55A868"}
    bar_colors  = [tier_colors[t] for t in tiers]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(names)), accs, color=bar_colors,
                  width=0.6, edgecolor="white", linewidth=1.2)

    # Accuracy labels
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=9.5)

    # Tier separators
    tier_changes = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i-1]]
    for tc in tier_changes:
        ax.axvline(tc - 0.5, color="#cccccc", linewidth=1.2, linestyle="--")

    # Tier labels on top
    tier_groups = {}
    for i, t in enumerate(tiers):
        tier_groups.setdefault(t, []).append(i)
    for t, idxs in tier_groups.items():
        mid = np.mean(idxs)
        ax.text(mid, 1.025, f"Tier {t}", ha="center", fontsize=10,
                fontweight="bold", color=tier_colors[t],
                transform=ax.get_xaxis_transform())

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_ylim(0.92, 1.04)
    ax.set_title("Classification Accuracy — All Models",
                 fontsize=14, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)

    legend_patches = [
        mpatches.Patch(color=tier_colors[t], label=f"Tier {t}")
        for t in sorted(tier_colors)
    ]
    ax.legend(handles=legend_patches, fontsize=10, loc="lower right")

    out = os.path.join(RESULTS_DIR, "4_all_models_bar.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — Feature Violin Plots
# ─────────────────────────────────────────────────────────────────────────────

def fig5_feature_violins(raw_features):
    print("\n[5/6] Feature violin plots ...")

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes = axes.flatten()

    for feat_idx, (ax, fname) in enumerate(zip(axes, FEATURE_NAMES)):
        data_per_class = [raw_features[cls][:, feat_idx] for cls in range(3)]

        # Violin
        parts = ax.violinplot(data_per_class, positions=[0, 1, 2],
                              showmedians=True, showextrema=False,
                              widths=0.65)
        for i, (pc, col) in enumerate(zip(parts["bodies"], CLASS_COLORS)):
            pc.set_facecolor(col)
            pc.set_alpha(0.65)
            pc.set_edgecolor(col)
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(2)

        # Strip jitter
        for i, (data, col) in enumerate(zip(data_per_class, CLASS_COLORS)):
            jitter = np.random.uniform(-0.08, 0.08, len(data))
            ax.scatter(np.full(len(data), i) + jitter, data,
                       s=6, color=col, alpha=0.3, zorder=3)

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([n.split("-")[0] for n in CLASS_NAMES], fontsize=8)
        ax.set_title(fname.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Feature Distributions by Graph Type  (Tier 1 — Hand-Crafted Features)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "5_feature_violins.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 — Feature Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def fig6_feature_heatmap(raw_features):
    print("\n[6/6] Feature heatmap ...")

    # Mean feature value per class, z-scored per feature
    class_means = np.array([raw_features[cls].mean(axis=0) for cls in range(3)])
    mean_       = class_means.mean(axis=0)
    std_        = class_means.std(axis=0) + 1e-8
    z_scored    = (class_means - mean_) / std_

    short_names = [n.replace("_", "\n") for n in FEATURE_NAMES]
    cmap        = plt.cm.RdBu_r

    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(z_scored, cmap=cmap, aspect="auto",
                   vmin=-2.0, vmax=2.0)

    # Cell annotations
    for i in range(3):
        for j in range(9):
            raw_val = class_means[i, j]
            z_val   = z_scored[i, j]
            txt_col = "white" if abs(z_val) > 1.2 else "black"
            ax.text(j, i, f"{raw_val:.3f}", ha="center", va="center",
                    fontsize=8.5, color=txt_col, fontweight="bold")

    ax.set_xticks(range(9))
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels(CLASS_NAMES, fontsize=11, fontweight="bold")
    ax.set_title("Mean Feature Values per Graph Type  "
                 "(colour = z-score, text = raw mean)",
                 fontsize=13, fontweight="bold", pad=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("z-score", fontsize=10)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "6_feature_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)
    torch.manual_seed(42)

    print("=" * 60)
    print("Generating Publication-Quality Figures")
    print("=" * 60)

    # ── Pre-compute shared data ────────────────────────────────────────────
    print("\n[Prep] Computing structural features (100 graphs/class) ...")
    _, _, raw_features = build_feature_data(n_per_class=100)

    print("[Prep] Loading GIN + extracting t-SNE embeddings ...")
    model = build_model("GIN", IN_CHANNELS)
    model.load_state_dict(
        torch.load(os.path.join(WEIGHTS_DIR, "weights_GIN.pt"),
                   map_location="cpu")
    )
    proj, tsne_labels = build_tsne_embeddings(model, n_per_class=200)

    # ── Generate all six figures ───────────────────────────────────────────
    fig1_dataset_overview()
    fig2_radar_chart(raw_features)
    fig3_tsne(proj, tsne_labels)
    fig4_all_models_bar()
    fig5_feature_violins(raw_features)
    fig6_feature_heatmap(raw_features)

    print("\n" + "=" * 60)
    print("All figures saved to  results/poster_report/")
    print("=" * 60)


if __name__ == "__main__":
    main()
