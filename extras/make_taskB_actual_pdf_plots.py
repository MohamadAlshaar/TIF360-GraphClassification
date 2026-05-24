"""
make_taskB_actual_pdf_plots.py
------------------------------
Runs the report/poster version of Task B.

Task B asks whether models can predict the hidden Watts-Strogatz rewiring
probability p from topology. This is harder than Task A classification because
all graphs come from the same WS family and the target is continuous.

The script produces two related analyses:

1. Clean p prediction on a random train/validation/test split of 900 WS graphs.
2. Generalization to an unseen p range: train on low/high p and test on the
   held-out middle range.

Main outputs
------------
results/extras/ws_parameter_regression/
  results_summary_poster_run.txt
  predicted_vs_true_actual_data.csv
  predicted_vs_true_poster.pdf
  clean_p_prediction_stacked_poster.pdf
  mae_vs_edge_removal_actual_data.csv
  mae_vs_edge_removal_poster.pdf

results/extras/ws_unseen_p_generalization/
  results_summary_poster_run.txt
  unseen_p_metrics_actual_data.csv
  unseen_p_predicted_vs_true_actual_data.csv
  unseen_p_mae_bar_poster.pdf
  unseen_p_predicted_vs_true_poster.pdf
"""

import os
import random
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool


# ============================================================
# GLOBAL SETTINGS
# ============================================================

SEED = 42
N_NODES = 100
WS_K = 6

CLEAN_N_GRAPHS = 900
CLEAN_EPOCHS = 100
UNSEEN_EPOCHS = 120

DEVICE = torch.device("cpu")

OUT_CLEAN = "results/extras/ws_parameter_regression"
OUT_UNSEEN = "results/extras/ws_unseen_p_generalization"

os.makedirs(OUT_CLEAN, exist_ok=True)
os.makedirs(OUT_UNSEEN, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# POSTER PLOT STYLE
# ============================================================

def set_poster_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 18,
        "axes.titlesize": 22,
        "axes.labelsize": 20,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 16,
        "legend.frameon": True,
        "legend.edgecolor": "0.75",
        "legend.facecolor": "white",
        "lines.linewidth": 3.0,
        "lines.markersize": 9,
        "axes.linewidth": 1.5,
        "grid.linewidth": 1.0,
    })


COLORS = {
    "Random Forest": "#2878B8",
    "GCN degree-only": "#D97836",
    "GIN rich": "#2E8B57",
}


# ============================================================
# GRAPH GENERATION AND FEATURES
# ============================================================

@dataclass
class GraphSample:
    G: nx.Graph
    p: float


def make_ws_graph(p, seed):
    return nx.watts_strogatz_graph(n=N_NODES, k=WS_K, p=float(p), seed=int(seed))


def extract_graph_stats(G):
    degrees = np.array([d for _, d in G.degree()], dtype=float)
    std_deg = degrees.std()

    if std_deg > 1e-12:
        skew_deg = float(skew(degrees))
        kurt_deg = float(kurtosis(degrees))
    else:
        skew_deg = 0.0
        kurt_deg = 0.0

    density = nx.density(G)
    avg_clust = nx.average_clustering(G)
    transit = nx.transitivity(G)

    if nx.is_connected(G):
        largest = G
    else:
        largest = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        avg_path = nx.average_shortest_path_length(largest)
        diameter = nx.diameter(largest)

    return np.array([
        degrees.mean(),
        std_deg,
        skew_deg,
        kurt_deg,
        density,
        avg_clust,
        transit,
        avg_path,
        diameter,
    ], dtype=np.float32)


def node_features_degree_only(G):
    degrees = np.array([d for _, d in G.degree()], dtype=np.float32)
    degrees = degrees / (degrees.max() + 1e-8)
    return degrees.reshape(-1, 1)


def node_features_rich(G):
    degrees = np.array([d for _, d in G.degree()], dtype=np.float32)
    clustering = np.array(list(nx.clustering(G).values()), dtype=np.float32)
    triangles = np.array(list(nx.triangles(G).values()), dtype=np.float32)

    try:
        core = np.array(list(nx.core_number(G).values()), dtype=np.float32)
    except nx.NetworkXError:
        core = np.zeros_like(degrees, dtype=np.float32)

    X = np.vstack([degrees, clustering, triangles, core]).T.astype(np.float32)

    # normalize each feature column
    for j in range(X.shape[1]):
        m = X[:, j].max()
        if m > 0:
            X[:, j] /= m

    return X


def pyg_data_from_graph(G, p, feature_type):
    if feature_type == "degree":
        x = node_features_degree_only(G)
    elif feature_type == "rich":
        x = node_features_rich(G)
    else:
        raise ValueError("feature_type must be 'degree' or 'rich'")

    edge_index = torch.tensor(
        list(G.edges()) + [(v, u) for u, v in G.edges()],
        dtype=torch.long
    ).t().contiguous()

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor([float(p)], dtype=torch.float32)
    )


def remove_edges(G, removal_rate, seed):
    rng = np.random.default_rng(seed)
    H = G.copy()
    edges = list(H.edges())
    n_remove = int(round(removal_rate * len(edges)))

    if n_remove > 0:
        remove_idx = rng.choice(len(edges), size=n_remove, replace=False)
        edges_to_remove = [edges[i] for i in remove_idx]
        H.remove_edges_from(edges_to_remove)

    return H


# ============================================================
# MODELS
# ============================================================

class GCNRegressor(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return torch.sigmoid(self.head(x)).view(-1)


class GINRegressor(nn.Module):
    def __init__(self, in_channels=4, hidden_dim=64):
        super().__init__()

        def mlp(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )

        self.conv1 = GINConv(mlp(in_channels, hidden_dim))
        self.conv2 = GINConv(mlp(hidden_dim, hidden_dim))
        self.conv3 = GINConv(mlp(hidden_dim, hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return torch.sigmoid(self.head(x)).view(-1)


def train_gnn(model, train_loader, val_loader, epochs, name):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_mae = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.batch)
            loss = F.mse_loss(pred, batch.y.view(-1))
            loss.backward()
            opt.step()
            total_loss += loss.item()

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            val_mae = evaluate_gnn(model, val_loader)[0]
            print(f"[{name}] epoch {epoch:03d}/{epochs}  train_mse={total_loss/len(train_loader):.4f}  val_mae={val_mae:.4f}")

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def evaluate_gnn(model, loader):
    y_true, y_pred = [], []
    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            pred = model(batch.x, batch.edge_index, batch.batch)
            y_pred.extend(pred.cpu().numpy().tolist())
            y_true.extend(batch.y.view(-1).cpu().numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)

    return mae, rmse, r2, y_true, y_pred


# ============================================================
# PLOTTING
# ============================================================

def save_both(fig, path_without_ext):
    fig.savefig(path_without_ext + ".pdf", bbox_inches="tight")
    fig.savefig(path_without_ext + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_predicted_vs_true(y_true, pred_dict, out_path, title, shade_seen=False):
    set_poster_style()

    fig, ax = plt.subplots(figsize=(10.5, 8))

    if shade_seen:
        ax.axvspan(0.00, 0.30, color="#E8F0F7", alpha=0.9, label="seen during training")
        ax.axvspan(0.70, 1.00, color="#E8F0F7", alpha=0.9)

    for label, pred in pred_dict.items():
        ax.scatter(
            y_true,
            pred,
            s=64,
            alpha=0.70,
            color=COLORS[label],
            label=label,
            edgecolors="none",
        )

    ax.plot([0, 1], [0, 1], "--", color="#1F2933", linewidth=2.8, label="perfect prediction")

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("True rewiring probability $p$", fontweight="bold")
    ax.set_ylabel("Predicted $p$", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=14)

    ax.grid(True, alpha=0.35)
    leg = ax.legend(loc="upper left", frameon=True, markerscale=1.35)
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_both(fig, out_path)


def plot_mae_vs_edge_removal(removal_rates, mae_dict, out_path):
    set_poster_style()

    fig, ax = plt.subplots(figsize=(10.8, 6.8))

    for label, values in mae_dict.items():
        ax.plot(
            np.array(removal_rates) * 100,
            values,
            marker="o",
            linewidth=3.2,
            markersize=10,
            color=COLORS[label],
            label=label,
        )

    ax.set_xlabel("Removed edges (%)", fontweight="bold")
    ax.set_ylabel("Mean absolute error in predicted $p$", fontweight="bold")
    ax.set_title("Robustness of hidden-parameter prediction", fontweight="bold", pad=14)

    ax.set_ylim(0.0, max(max(v) for v in mae_dict.values()) + 0.04)
    ax.grid(True, alpha=0.35)

    leg = ax.legend(loc="upper left", frameon=True)
    for t in leg.get_texts():
        t.set_fontweight("bold")

    save_both(fig, out_path)


def plot_unseen_mae_bar(metrics, out_path):
    set_poster_style()

    labels = ["Random Forest", "GCN degree-only", "GIN rich"]
    values = [metrics[x][0] for x in labels]
    colors = [COLORS[x] for x in labels]

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    bars = ax.bar(labels, values, color=colors, edgecolor="#1F2933", linewidth=1.0)

    ax.set_ylabel("MAE on unseen $p$-range", fontweight="bold")
    ax.set_title("Held-out middle $p$-range generalization", fontweight="bold", pad=14)
    ax.set_ylim(0, max(values) + 0.06)
    ax.grid(axis="y", alpha=0.30)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.008,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=17,
            fontweight="bold",
        )

    ax.set_xticklabels(labels, rotation=12, ha="right", fontweight="bold")

    save_both(fig, out_path)


# ============================================================
# CLEAN WS PARAMETER REGRESSION
# ============================================================

def run_clean_parameter_prediction():
    print("\n" + "=" * 70)
    print("TASK B1: hidden-parameter prediction on clean WS graphs")
    print("=" * 70)

    set_seed(SEED)
    rng = np.random.default_rng(SEED)

    samples = []
    for i in range(CLEAN_N_GRAPHS):
        p = float(rng.uniform(0.0, 1.0))
        G = make_ws_graph(p, seed=SEED + i)
        samples.append(GraphSample(G, p))

    indices = np.arange(len(samples))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=SEED)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=SEED)

    train = [samples[i] for i in train_idx]
    val = [samples[i] for i in val_idx]
    test = [samples[i] for i in test_idx]

    print(f"Graphs: {len(samples)}")
    print(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
    print(f"Target p range: {min(s.p for s in samples):.3f} to {max(s.p for s in samples):.3f}")

    # Random Forest
    scaler = StandardScaler()
    X_train = np.vstack([extract_graph_stats(s.G) for s in train])
    X_test = np.vstack([extract_graph_stats(s.G) for s in test])
    y_train = np.array([s.p for s in train])
    y_test = np.array([s.p for s in test])

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)

    rf_metrics = (
        mean_absolute_error(y_test, rf_pred),
        mean_squared_error(y_test, rf_pred) ** 0.5,
        r2_score(y_test, rf_pred),
    )
    print(f"Random Forest: MAE={rf_metrics[0]:.4f}, RMSE={rf_metrics[1]:.4f}, R2={rf_metrics[2]:.4f}")

    # GCN
    gcn_train = [pyg_data_from_graph(s.G, s.p, "degree") for s in train]
    gcn_val = [pyg_data_from_graph(s.G, s.p, "degree") for s in val]
    gcn_test = [pyg_data_from_graph(s.G, s.p, "degree") for s in test]

    gcn = GCNRegressor(in_channels=1)
    gcn = train_gnn(
        gcn,
        DataLoader(gcn_train, batch_size=32, shuffle=True),
        DataLoader(gcn_val, batch_size=64, shuffle=False),
        CLEAN_EPOCHS,
        "GCN degree-only",
    )
    gcn_metrics = evaluate_gnn(gcn, DataLoader(gcn_test, batch_size=64, shuffle=False))
    gcn_pred = gcn_metrics[4]
    print(f"GCN degree-only: MAE={gcn_metrics[0]:.4f}, RMSE={gcn_metrics[1]:.4f}, R2={gcn_metrics[2]:.4f}")

    # GIN
    gin_train = [pyg_data_from_graph(s.G, s.p, "rich") for s in train]
    gin_val = [pyg_data_from_graph(s.G, s.p, "rich") for s in val]
    gin_test = [pyg_data_from_graph(s.G, s.p, "rich") for s in test]

    gin = GINRegressor(in_channels=4)
    gin = train_gnn(
        gin,
        DataLoader(gin_train, batch_size=32, shuffle=True),
        DataLoader(gin_val, batch_size=64, shuffle=False),
        CLEAN_EPOCHS,
        "GIN rich",
    )
    gin_metrics = evaluate_gnn(gin, DataLoader(gin_test, batch_size=64, shuffle=False))
    gin_pred = gin_metrics[4]
    print(f"GIN rich: MAE={gin_metrics[0]:.4f}, RMSE={gin_metrics[1]:.4f}, R2={gin_metrics[2]:.4f}")

    # Save actual prediction data
    pred_df = pd.DataFrame({
        "true_p": y_test,
        "Random Forest": rf_pred,
        "GCN degree-only": gcn_pred,
        "GIN rich": gin_pred,
    })
    pred_df.to_csv(os.path.join(OUT_CLEAN, "predicted_vs_true_actual_data.csv"), index=False)

    plot_predicted_vs_true(
        y_test,
        {
            "Random Forest": rf_pred,
            "GCN degree-only": gcn_pred,
            "GIN rich": gin_pred,
        },
        os.path.join(OUT_CLEAN, "predicted_vs_true_poster"),
        "Hidden-parameter prediction on clean WS graphs",
        shade_seen=False,
    )

    # Robustness after edge removal
    removal_rates = [0.00, 0.10, 0.25, 0.40, 0.50]
    mae = {
        "Random Forest": [],
        "GCN degree-only": [],
        "GIN rich": [],
    }

    for r in removal_rates:
        perturbed = [GraphSample(remove_edges(s.G, r, seed=SEED + 10000 + i), s.p) for i, s in enumerate(test)]

        X_r = np.vstack([extract_graph_stats(s.G) for s in perturbed])
        y_r = np.array([s.p for s in perturbed])
        rf_r = rf.predict(scaler.transform(X_r))
        mae["Random Forest"].append(mean_absolute_error(y_r, rf_r))

        gcn_r = [pyg_data_from_graph(s.G, s.p, "degree") for s in perturbed]
        gcn_r_metrics = evaluate_gnn(gcn, DataLoader(gcn_r, batch_size=64, shuffle=False))
        mae["GCN degree-only"].append(gcn_r_metrics[0])

        gin_r = [pyg_data_from_graph(s.G, s.p, "rich") for s in perturbed]
        gin_r_metrics = evaluate_gnn(gin, DataLoader(gin_r, batch_size=64, shuffle=False))
        mae["GIN rich"].append(gin_r_metrics[0])

        print(
            f"edge_removal={r:.2f}  "
            f"RF_MAE={mae['Random Forest'][-1]:.4f}  "
            f"GCN_MAE={mae['GCN degree-only'][-1]:.4f}  "
            f"GIN_MAE={mae['GIN rich'][-1]:.4f}"
        )

    robust_df = pd.DataFrame({
        "edge_removal": removal_rates,
        "Random Forest": mae["Random Forest"],
        "GCN degree-only": mae["GCN degree-only"],
        "GIN rich": mae["GIN rich"],
    })
    robust_df.to_csv(os.path.join(OUT_CLEAN, "mae_vs_edge_removal_actual_data.csv"), index=False)

    plot_mae_vs_edge_removal(
        removal_rates,
        mae,
        os.path.join(OUT_CLEAN, "mae_vs_edge_removal_poster"),
    )

    # Save summary
    summary_path = os.path.join(OUT_CLEAN, "results_summary_poster_run.txt")
    with open(summary_path, "w") as f:
        f.write("Watts-Strogatz hidden-parameter regression\n")
        f.write("=" * 60 + "\n")
        f.write(f"Graphs: {len(samples)}\n")
        f.write(f"Nodes per graph: {N_NODES}\n")
        f.write("Task: predict Watts-Strogatz rewiring probability p from topology\n")
        f.write(f"Split: train={len(train)}, val={len(val)}, test={len(test)}\n\n")

        f.write("Clean test performance\n")
        f.write("-" * 60 + "\n")
        f.write(f"Random Forest:     MAE={rf_metrics[0]:.4f}  RMSE={rf_metrics[1]:.4f}  R2={rf_metrics[2]:.4f}\n")
        f.write(f"GCN degree-only:   MAE={gcn_metrics[0]:.4f}  RMSE={gcn_metrics[1]:.4f}  R2={gcn_metrics[2]:.4f}\n")
        f.write(f"GIN rich features: MAE={gin_metrics[0]:.4f}  RMSE={gin_metrics[1]:.4f}  R2={gin_metrics[2]:.4f}\n\n")

        f.write("Robustness: MAE after edge removal\n")
        f.write("-" * 60 + "\n")
        for name, values in mae.items():
            f.write(name + "\n")
            for r, value in zip(removal_rates, values):
                f.write(f"  edge_removal={r:.2f}  MAE={value:.4f}\n")
            f.write("\n")

    print(f"Saved clean summary -> {summary_path}")

    return rf, gcn, gin


# ============================================================
# UNSEEN-P GENERALIZATION
# ============================================================

def run_unseen_p_generalization():
    print("\n" + "=" * 70)
    print("TASK B2: generalization to unseen WS rewiring probabilities")
    print("=" * 70)

    set_seed(SEED)

    samples = []
    p_values = np.linspace(0.0, 1.0, 101)

    counter = 0
    for p in p_values:
        for _ in range(8):
            G = make_ws_graph(p, seed=SEED + 50000 + counter)
            samples.append(GraphSample(G, float(p)))
            counter += 1

    seen = [s for s in samples if s.p <= 0.30 or s.p >= 0.70]
    unseen = [s for s in samples if 0.30 < s.p < 0.70]

    train, val = train_test_split(seen, test_size=0.25, random_state=SEED)
    test = unseen

    print(f"Train graphs: {len(train)}")
    print(f"Validation graphs: {len(val)}")
    print(f"Test graphs from unseen middle p-range: {len(test)}")

    # Random Forest
    scaler = StandardScaler()
    X_train = np.vstack([extract_graph_stats(s.G) for s in train])
    X_test = np.vstack([extract_graph_stats(s.G) for s in test])
    y_train = np.array([s.p for s in train])
    y_test = np.array([s.p for s in test])

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)

    rf_metrics = (
        mean_absolute_error(y_test, rf_pred),
        mean_squared_error(y_test, rf_pred) ** 0.5,
        r2_score(y_test, rf_pred),
    )
    print(f"Random Forest unseen-p: MAE={rf_metrics[0]:.4f}, RMSE={rf_metrics[1]:.4f}, R2={rf_metrics[2]:.4f}")

    # GCN
    gcn_train = [pyg_data_from_graph(s.G, s.p, "degree") for s in train]
    gcn_val = [pyg_data_from_graph(s.G, s.p, "degree") for s in val]
    gcn_test = [pyg_data_from_graph(s.G, s.p, "degree") for s in test]

    gcn = GCNRegressor(in_channels=1)
    gcn = train_gnn(
        gcn,
        DataLoader(gcn_train, batch_size=32, shuffle=True),
        DataLoader(gcn_val, batch_size=64, shuffle=False),
        UNSEEN_EPOCHS,
        "GCN degree-only unseen-p",
    )
    gcn_metrics = evaluate_gnn(gcn, DataLoader(gcn_test, batch_size=64, shuffle=False))
    gcn_pred = gcn_metrics[4]
    print(f"GCN degree-only unseen-p: MAE={gcn_metrics[0]:.4f}, RMSE={gcn_metrics[1]:.4f}, R2={gcn_metrics[2]:.4f}")

    # GIN
    gin_train = [pyg_data_from_graph(s.G, s.p, "rich") for s in train]
    gin_val = [pyg_data_from_graph(s.G, s.p, "rich") for s in val]
    gin_test = [pyg_data_from_graph(s.G, s.p, "rich") for s in test]

    gin = GINRegressor(in_channels=4)
    gin = train_gnn(
        gin,
        DataLoader(gin_train, batch_size=32, shuffle=True),
        DataLoader(gin_val, batch_size=64, shuffle=False),
        UNSEEN_EPOCHS,
        "GIN rich unseen-p",
    )
    gin_metrics = evaluate_gnn(gin, DataLoader(gin_test, batch_size=64, shuffle=False))
    gin_pred = gin_metrics[4]
    print(f"GIN rich unseen-p: MAE={gin_metrics[0]:.4f}, RMSE={gin_metrics[1]:.4f}, R2={gin_metrics[2]:.4f}")

    # Save actual prediction data
    pred_df = pd.DataFrame({
        "true_p": y_test,
        "Random Forest": rf_pred,
        "GCN degree-only": gcn_pred,
        "GIN rich": gin_pred,
    })
    pred_df.to_csv(os.path.join(OUT_UNSEEN, "unseen_p_predicted_vs_true_actual_data.csv"), index=False)

    plot_predicted_vs_true(
        y_test,
        {
            "Random Forest": rf_pred,
            "GCN degree-only": gcn_pred,
            "GIN rich": gin_pred,
        },
        os.path.join(OUT_UNSEEN, "unseen_p_predicted_vs_true_poster"),
        "Generalization to unseen WS rewiring probabilities",
        shade_seen=True,
    )

    metrics = {
        "Random Forest": rf_metrics,
        "GCN degree-only": gcn_metrics[:3],
        "GIN rich": gin_metrics[:3],
    }

    pd.DataFrame({
        "model": list(metrics.keys()),
        "MAE": [metrics[k][0] for k in metrics],
        "RMSE": [metrics[k][1] for k in metrics],
        "R2": [metrics[k][2] for k in metrics],
    }).to_csv(os.path.join(OUT_UNSEEN, "unseen_p_metrics_actual_data.csv"), index=False)

    plot_unseen_mae_bar(
        metrics,
        os.path.join(OUT_UNSEEN, "unseen_p_mae_bar_poster"),
    )

    summary_path = os.path.join(OUT_UNSEEN, "results_summary_poster_run.txt")
    with open(summary_path, "w") as f:
        f.write("Unseen-p generalization for Watts-Strogatz parameter prediction\n")
        f.write("=" * 70 + "\n")
        f.write(f"Nodes per graph: {N_NODES}\n")
        f.write(f"WS neighborhood k: {WS_K}\n")
        f.write("Graphs per p-value: 8\n")
        f.write("Task: predict WS rewiring probability p from topology\n")
        f.write("Train/val p-ranges: [0.00, 0.30] and [0.70, 1.00]\n")
        f.write("Test p-range: (0.30, 0.70), unseen during training\n\n")
        f.write(f"Train graphs: {len(train)}\n")
        f.write(f"Validation graphs: {len(val)}\n")
        f.write(f"Test graphs: {len(test)}\n\n")
        f.write("Unseen-p test performance\n")
        f.write("-" * 70 + "\n")
        f.write(f"Random Forest:     MAE={rf_metrics[0]:.4f}  RMSE={rf_metrics[1]:.4f}  R2={rf_metrics[2]:.4f}\n")
        f.write(f"GCN degree-only:   MAE={gcn_metrics[0]:.4f}  RMSE={gcn_metrics[1]:.4f}  R2={gcn_metrics[2]:.4f}\n")
        f.write(f"GIN rich features: MAE={gin_metrics[0]:.4f}  RMSE={gin_metrics[1]:.4f}  R2={gin_metrics[2]:.4f}\n")

    print(f"Saved unseen-p summary -> {summary_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Using device: {DEVICE}")
    run_clean_parameter_prediction()
    run_unseen_p_generalization()

    print("\nDone.")
    print("\nPoster-quality files saved:")
    print(f"  {OUT_CLEAN}/predicted_vs_true_poster.pdf")
    print(f"  {OUT_CLEAN}/mae_vs_edge_removal_poster.pdf")
    print(f"  {OUT_UNSEEN}/unseen_p_predicted_vs_true_poster.pdf")
    print(f"  {OUT_UNSEEN}/unseen_p_mae_bar_poster.pdf")
    print("\nActual data CSVs also saved in the same folders.")


if __name__ == "__main__":
    main()
