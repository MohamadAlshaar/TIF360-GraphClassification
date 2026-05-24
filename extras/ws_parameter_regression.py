"""
WS rewiring-probability regression
----------------------------------
Harder extension for Topic F.

Instead of only classifying graph families, this experiment asks:

    Can a model infer the hidden Watts-Strogatz rewiring probability p
    from graph topology alone?

This is less obvious than WS/BA/RR classification because p changes graph
structure gradually rather than defining a clean class label.

Outputs:
    results/extras/ws_parameter_regression/results_summary.txt
    results/extras/ws_parameter_regression/predicted_vs_true.png
    results/extras/ws_parameter_regression/mae_vs_edge_removal.png
"""

import os
import sys
import math
import random
import warnings

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool


# ---------------------------------------------------------------------
# Paths and imports
# ---------------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from data.simulate_graphs import generate_watts_strogatz

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "extras", "ws_parameter_regression")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------

def largest_component(G):
    if nx.is_connected(G):
        return G
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()


def remove_random_edges(G, removal_rate, seed=None):
    """
    Remove a fraction of edges and return a new graph.

    We recompute node features after corruption, so the model cannot
    accidentally see the original degree sequence.
    """
    rng = random.Random(seed)
    H = G.copy()
    edges = list(H.edges())
    rng.shuffle(edges)
    n_remove = int(removal_rate * len(edges))
    H.remove_edges_from(edges[:n_remove])

    # Avoid isolated failure cases for path statistics and GNNs.
    if H.number_of_edges() == 0:
        return G.copy()

    return H


def extract_graph_features(G):
    """
    Hand-crafted graph-level features for classical regression.
    """
    degrees = np.array([d for _, d in G.degree()], dtype=float)
    std_deg = degrees.std()

    mean_deg = degrees.mean()
    skew_deg = float(skew(degrees)) if std_deg > 0 else 0.0
    kurt_deg = float(kurtosis(degrees)) if std_deg > 0 else 0.0

    density = nx.density(G)
    avg_clust = nx.average_clustering(G)
    trans = nx.transitivity(G)

    L = largest_component(G)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            avg_path = nx.average_shortest_path_length(L)
            diameter = nx.diameter(L)
        except Exception:
            avg_path = np.nan
            diameter = np.nan

    return np.array([
        mean_deg,
        std_deg,
        skew_deg,
        kurt_deg,
        density,
        avg_clust,
        trans,
        avg_path,
        diameter,
    ], dtype=float)


def node_features(G, rich=False):
    """
    Node features for GNNs.

    degree-only:
        normalized degree

    rich:
        normalized degree
        clustering coefficient
        normalized triangle count
        normalized core number
    """
    degrees = np.array([d for _, d in G.degree()], dtype=np.float32)
    deg_norm = degrees / (degrees.max() + 1e-8)

    if not rich:
        return torch.tensor(deg_norm[:, None], dtype=torch.float)

    clustering_dict = nx.clustering(G)
    clustering = np.array([clustering_dict[i] for i in G.nodes()], dtype=np.float32)

    triangle_dict = nx.triangles(G)
    triangles = np.array([triangle_dict[i] for i in G.nodes()], dtype=np.float32)
    triangles = triangles / (triangles.max() + 1e-8)

    try:
        core_dict = nx.core_number(G)
        core = np.array([core_dict[i] for i in G.nodes()], dtype=np.float32)
        core = core / (core.max() + 1e-8)
    except Exception:
        core = np.zeros_like(deg_norm)

    X = np.vstack([deg_norm, clustering, triangles, core]).T
    return torch.tensor(X, dtype=torch.float)


def nx_to_pyg(G, p, rich=False):
    x = node_features(G, rich=rich)

    # PyG expects both directions for undirected message passing.
    edges = list(G.edges())
    if len(edges) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_array = np.array(edges, dtype=np.int64).T
        rev_array = edge_array[::-1]
        edge_index = torch.tensor(np.hstack([edge_array, rev_array]), dtype=torch.long)

    y = torch.tensor([p], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, y=y)


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

def build_ws_dataset(n_graphs=900, n_nodes=100):
    """
    Generate Watts-Strogatz graphs and store their hidden rewiring p.
    """
    graphs = []
    targets = []

    for _ in range(n_graphs):
        G, p, k = generate_watts_strogatz(n_nodes, with_label=True)
        graphs.append(G)
        targets.append(float(p))

    return graphs, np.array(targets, dtype=float)


def split_indices(n):
    idx = np.arange(n)
    train_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=SEED)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, random_state=SEED)
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------

class GCNRegressor(nn.Module):
    def __init__(self, in_channels=1, hidden=64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.conv3 = GCNConv(hidden, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.head(x).view(-1)


class GINRegressor(nn.Module):
    def __init__(self, in_channels=4, hidden=64):
        super().__init__()

        def mlp(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )

        self.conv1 = GINConv(mlp(in_channels, hidden))
        self.conv2 = GINConv(mlp(hidden, hidden))
        self.conv3 = GINConv(mlp(hidden, hidden))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.head(x).view(-1)


# ---------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def train_gnn(model, train_loader, val_loader, device, epochs=100, lr=1e-3, name="GNN"):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    best_state = None
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.batch)
            loss = loss_fn(pred, batch.y.view(-1))
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * batch.num_graphs

        train_loss = total_loss / len(train_loader.dataset)

        val_mae, _, _ = eval_gnn(model, val_loader, device)
        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"[{name}] epoch {epoch:03d}/{epochs}  train_mse={train_loss:.4f}  val_mae={val_mae:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


@torch.no_grad()
def predict_gnn(model, loader, device):
    model.eval()
    preds = []
    ys = []

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch.x, batch.edge_index, batch.batch)
        preds.extend(pred.cpu().numpy().tolist())
        ys.extend(batch.y.view(-1).cpu().numpy().tolist())

    preds = np.clip(np.array(preds), 0.0, 1.0)
    ys = np.array(ys)
    return ys, preds


@torch.no_grad()
def eval_gnn(model, loader, device):
    y, pred = predict_gnn(model, loader, device)
    return regression_metrics(y, pred)


def make_loader(graphs, targets, indices, rich=False, batch_size=32, shuffle=False):
    data = [nx_to_pyg(graphs[i], targets[i], rich=rich) for i in indices]
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


def make_corrupted_loader(graphs, targets, indices, removal_rate, rich=False, batch_size=32):
    data = []
    for j, i in enumerate(indices):
        H = remove_random_edges(graphs[i], removal_rate, seed=SEED + 1000 * j + int(removal_rate * 100))
        data.append(nx_to_pyg(H, targets[i], rich=rich))
    return DataLoader(data, batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    n_graphs = 900
    n_nodes = 100

    print("\nBuilding WS regression dataset...")
    graphs, p_values = build_ws_dataset(n_graphs=n_graphs, n_nodes=n_nodes)
    train_idx, val_idx, test_idx = split_indices(len(graphs))

    print(f"Graphs: {len(graphs)}")
    print(f"Nodes per graph: {n_nodes}")
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"Target p range: {p_values.min():.3f} to {p_values.max():.3f}")

    # -------------------------------------------------------------
    # Classical baseline
    # -------------------------------------------------------------
    print("\n1) Training Random Forest on graph-level structural statistics...")

    X = np.vstack([extract_graph_features(G) for G in graphs])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    rf = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(
            n_estimators=300,
            random_state=SEED,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    )

    rf.fit(X[train_idx], p_values[train_idx])
    rf_pred = np.clip(rf.predict(X[test_idx]), 0.0, 1.0)
    rf_metrics = regression_metrics(p_values[test_idx], rf_pred)
    print(f"Random Forest test: MAE={rf_metrics[0]:.4f}, RMSE={rf_metrics[1]:.4f}, R2={rf_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # GCN degree-only
    # -------------------------------------------------------------
    print("\n2) Training GCN regressor with degree-only node features...")

    gcn_train = make_loader(graphs, p_values, train_idx, rich=False, shuffle=True)
    gcn_val = make_loader(graphs, p_values, val_idx, rich=False)
    gcn_test = make_loader(graphs, p_values, test_idx, rich=False)

    gcn = GCNRegressor(in_channels=1)
    gcn = train_gnn(gcn, gcn_train, gcn_val, device, epochs=100, lr=1e-3, name="GCN degree-only")
    gcn_y, gcn_pred = predict_gnn(gcn, gcn_test, device)
    gcn_metrics = regression_metrics(gcn_y, gcn_pred)
    print(f"GCN test: MAE={gcn_metrics[0]:.4f}, RMSE={gcn_metrics[1]:.4f}, R2={gcn_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # GIN rich features
    # -------------------------------------------------------------
    print("\n3) Training GIN regressor with richer structural node features...")

    gin_train = make_loader(graphs, p_values, train_idx, rich=True, shuffle=True)
    gin_val = make_loader(graphs, p_values, val_idx, rich=True)
    gin_test = make_loader(graphs, p_values, test_idx, rich=True)

    gin = GINRegressor(in_channels=4)
    gin = train_gnn(gin, gin_train, gin_val, device, epochs=100, lr=1e-3, name="GIN rich")
    gin_y, gin_pred = predict_gnn(gin, gin_test, device)
    gin_metrics = regression_metrics(gin_y, gin_pred)
    print(f"GIN test: MAE={gin_metrics[0]:.4f}, RMSE={gin_metrics[1]:.4f}, R2={gin_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # Robustness under edge removal
    # -------------------------------------------------------------
    print("\n4) Robustness: predicting p after random edge removal...")

    removal_rates = [0.0, 0.10, 0.25, 0.40, 0.50]

    robustness = {
        "Random Forest": [],
        "GCN degree-only": [],
        "GIN rich": [],
    }

    for r in removal_rates:
        # RF corrupted graph-level features
        X_corr = []
        y_corr = []
        for j, i in enumerate(test_idx):
            H = remove_random_edges(graphs[i], r, seed=SEED + 2000 * j + int(r * 100))
            X_corr.append(extract_graph_features(H))
            y_corr.append(p_values[i])

        X_corr = np.nan_to_num(np.vstack(X_corr), nan=0.0, posinf=0.0, neginf=0.0)
        y_corr = np.array(y_corr)
        pred_corr = np.clip(rf.predict(X_corr), 0.0, 1.0)
        mae_rf = mean_absolute_error(y_corr, pred_corr)
        robustness["Random Forest"].append(mae_rf)

        # GCN corrupted
        loader_corr_gcn = make_corrupted_loader(graphs, p_values, test_idx, r, rich=False)
        mae_gcn, _, _ = eval_gnn(gcn, loader_corr_gcn, device)
        robustness["GCN degree-only"].append(mae_gcn)

        # GIN corrupted
        loader_corr_gin = make_corrupted_loader(graphs, p_values, test_idx, r, rich=True)
        mae_gin, _, _ = eval_gnn(gin, loader_corr_gin, device)
        robustness["GIN rich"].append(mae_gin)

        print(
            f"edge_removal={r:.2f}  "
            f"RF_MAE={mae_rf:.4f}  "
            f"GCN_MAE={mae_gcn:.4f}  "
            f"GIN_MAE={mae_gin:.4f}"
        )

    # -------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------
    print("\nSaving plots...")

    # Predicted vs true
    plt.figure(figsize=(7, 6))
    plt.scatter(p_values[test_idx], rf_pred, alpha=0.7, label="Random Forest")
    plt.scatter(gcn_y, gcn_pred, alpha=0.7, label="GCN degree-only")
    plt.scatter(gin_y, gin_pred, alpha=0.7, label="GIN rich")
    plt.plot([0, 1], [0, 1], linestyle="--", label="perfect prediction")
    plt.xlabel("True rewiring probability p")
    plt.ylabel("Predicted p")
    plt.title("Hidden-parameter prediction on clean WS graphs")
    plt.legend()
    plt.tight_layout()
    pred_path = os.path.join(RESULTS_DIR, "predicted_vs_true.png")
    plt.savefig(pred_path, dpi=180)
    plt.close()

    # Robustness MAE
    plt.figure(figsize=(8, 5))
    for name, values in robustness.items():
        plt.plot([int(100 * r) for r in removal_rates], values, marker="o", label=name)
    plt.xlabel("Removed edges (%)")
    plt.ylabel("Mean absolute error in predicted p")
    plt.title("Robustness of hidden-parameter prediction")
    plt.legend()
    plt.tight_layout()
    robust_path = os.path.join(RESULTS_DIR, "mae_vs_edge_removal.png")
    plt.savefig(robust_path, dpi=180)
    plt.close()

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Watts-Strogatz hidden-parameter regression\n")
        f.write("=" * 60 + "\n")
        f.write(f"Graphs: {n_graphs}\n")
        f.write(f"Nodes per graph: {n_nodes}\n")
        f.write("Task: predict Watts-Strogatz rewiring probability p from topology\n")
        f.write(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}\n\n")

        f.write("Clean test performance\n")
        f.write("-" * 60 + "\n")
        f.write(f"Random Forest:     MAE={rf_metrics[0]:.4f}  RMSE={rf_metrics[1]:.4f}  R2={rf_metrics[2]:.4f}\n")
        f.write(f"GCN degree-only:   MAE={gcn_metrics[0]:.4f}  RMSE={gcn_metrics[1]:.4f}  R2={gcn_metrics[2]:.4f}\n")
        f.write(f"GIN rich features: MAE={gin_metrics[0]:.4f}  RMSE={gin_metrics[1]:.4f}  R2={gin_metrics[2]:.4f}\n\n")

        f.write("Robustness: MAE after edge removal\n")
        f.write("-" * 60 + "\n")
        for name, values in robustness.items():
            f.write(name + "\n")
            for r, mae in zip(removal_rates, values):
                f.write(f"  edge_removal={r:.2f}  MAE={mae:.4f}\n")
            f.write("\n")

    print(f"Saved summary -> {summary_path}")
    print(f"Saved plot -> {pred_path}")
    print(f"Saved plot -> {robust_path}")

    print("\nDone.")
    print("\nUse this as your new non-obvious experiment:")
    print("Clean WS/BA/RR classification is easy, so we test whether models can recover")
    print("the hidden continuous WS rewiring parameter p and how this degrades when")
    print("edges are missing.")


if __name__ == "__main__":
    main()
