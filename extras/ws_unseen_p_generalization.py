"""
Unseen-parameter generalization for Watts-Strogatz graphs
---------------------------------------------------------

Question:
    Can models infer the hidden WS rewiring probability p when tested on
    p-values from a range that was never seen during training?

This is harder than a random train/test split because the model must interpolate
to unseen structural regimes.

Train:
    p in [0.00, 0.30] and [0.70, 1.00]

Test:
    p in (0.30, 0.70)

Outputs:
    results/extras/ws_unseen_p_generalization/results_summary.txt
    results/extras/ws_unseen_p_generalization/unseen_p_predicted_vs_true.png
    results/extras/ws_unseen_p_generalization/unseen_p_mae_bar.png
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
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "extras", "ws_unseen_p_generalization")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------------------
# Watts-Strogatz generator with explicit p
# ---------------------------------------------------------------------

def generate_ws_explicit(n_nodes=100, k=6, p=0.1, seed=None):
    """
    Explicit WS generator so we control the exact p-range.
    """
    return nx.watts_strogatz_graph(n=n_nodes, k=k, p=p, seed=seed)


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def largest_component(G):
    if nx.is_connected(G):
        return G
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()


def extract_graph_features(G):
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
            avg_path = 0.0
            diameter = 0.0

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
# Dataset with held-out middle p-range
# ---------------------------------------------------------------------

def build_dataset(n_nodes=100, k=6, graphs_per_p=8):
    """
    Generate many WS graphs over a grid of p-values.

    Train/val p-values:
        [0.00, 0.30] U [0.70, 1.00]

    Test p-values:
        (0.30, 0.70)
    """
    train_graphs, train_p = [], []
    val_graphs, val_p = [], []
    test_graphs, test_p = [], []

    p_grid = np.round(np.linspace(0.0, 1.0, 101), 2)

    for p in p_grid:
        for rep in range(graphs_per_p):
            seed = SEED + int(p * 10000) + rep
            G = generate_ws_explicit(n_nodes=n_nodes, k=k, p=float(p), seed=seed)

            if p <= 0.30 or p >= 0.70:
                # split seen ranges into train/val
                if rep < int(0.8 * graphs_per_p):
                    train_graphs.append(G)
                    train_p.append(float(p))
                else:
                    val_graphs.append(G)
                    val_p.append(float(p))
            else:
                test_graphs.append(G)
                test_p.append(float(p))

    return (
        train_graphs, np.array(train_p, dtype=float),
        val_graphs, np.array(val_p, dtype=float),
        test_graphs, np.array(test_p, dtype=float),
    )


# ---------------------------------------------------------------------
# GNN models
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
# Training / evaluation
# ---------------------------------------------------------------------

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def make_loader(graphs, targets, rich=False, batch_size=32, shuffle=False):
    data = [nx_to_pyg(G, p, rich=rich) for G, p in zip(graphs, targets)]
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_gnn(model, loader, device):
    model.eval()
    preds, ys = [], []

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


def train_gnn(model, train_loader, val_loader, device, epochs=120, lr=1e-3, name="GNN"):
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

        val_mae, _, _ = eval_gnn(model, val_loader, device)

        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            train_mse = total_loss / len(train_loader.dataset)
            print(f"[{name}] epoch {epoch:03d}/{epochs}  train_mse={train_mse:.4f}  seen-val-mae={val_mae:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    n_nodes = 100
    k = 6
    graphs_per_p = 8

    print("\nBuilding unseen-p WS dataset...")
    train_graphs, train_p, val_graphs, val_p, test_graphs, test_p = build_dataset(
        n_nodes=n_nodes,
        k=k,
        graphs_per_p=graphs_per_p,
    )

    print(f"Nodes per graph: {n_nodes}")
    print(f"WS neighborhood k: {k}")
    print(f"Graphs per p-value: {graphs_per_p}")
    print(f"Train graphs from seen p-ranges: {len(train_graphs)}")
    print(f"Validation graphs from seen p-ranges: {len(val_graphs)}")
    print(f"Test graphs from unseen middle p-range: {len(test_graphs)}")
    print("Seen train/val p-ranges: [0.00, 0.30] and [0.70, 1.00]")
    print("Unseen test p-range: (0.30, 0.70)")

    # -------------------------------------------------------------
    # Random Forest
    # -------------------------------------------------------------
    print("\n1) Random Forest on graph-level statistics...")

    X_train = np.vstack([extract_graph_features(G) for G in train_graphs])
    X_val = np.vstack([extract_graph_features(G) for G in val_graphs])
    X_test = np.vstack([extract_graph_features(G) for G in test_graphs])

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    rf = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(
            n_estimators=300,
            random_state=SEED,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    )

    rf.fit(X_train, train_p)
    rf_pred = np.clip(rf.predict(X_test), 0.0, 1.0)
    rf_metrics = regression_metrics(test_p, rf_pred)

    print(f"Random Forest unseen-p test: MAE={rf_metrics[0]:.4f}, RMSE={rf_metrics[1]:.4f}, R2={rf_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # GCN degree-only
    # -------------------------------------------------------------
    print("\n2) GCN degree-only...")

    gcn_train = make_loader(train_graphs, train_p, rich=False, shuffle=True)
    gcn_val = make_loader(val_graphs, val_p, rich=False)
    gcn_test = make_loader(test_graphs, test_p, rich=False)

    gcn = GCNRegressor(in_channels=1)
    gcn = train_gnn(gcn, gcn_train, gcn_val, device, epochs=120, lr=1e-3, name="GCN degree-only")
    gcn_y, gcn_pred = predict_gnn(gcn, gcn_test, device)
    gcn_metrics = regression_metrics(gcn_y, gcn_pred)

    print(f"GCN unseen-p test: MAE={gcn_metrics[0]:.4f}, RMSE={gcn_metrics[1]:.4f}, R2={gcn_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # GIN rich
    # -------------------------------------------------------------
    print("\n3) GIN rich features...")

    gin_train = make_loader(train_graphs, train_p, rich=True, shuffle=True)
    gin_val = make_loader(val_graphs, val_p, rich=True)
    gin_test = make_loader(test_graphs, test_p, rich=True)

    gin = GINRegressor(in_channels=4)
    gin = train_gnn(gin, gin_train, gin_val, device, epochs=120, lr=1e-3, name="GIN rich")
    gin_y, gin_pred = predict_gnn(gin, gin_test, device)
    gin_metrics = regression_metrics(gin_y, gin_pred)

    print(f"GIN unseen-p test: MAE={gin_metrics[0]:.4f}, RMSE={gin_metrics[1]:.4f}, R2={gin_metrics[2]:.4f}")

    # -------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------
    print("\nSaving plots...")

    plt.figure(figsize=(8, 6))
    plt.scatter(test_p, rf_pred, alpha=0.75, label="Random Forest")
    plt.scatter(gcn_y, gcn_pred, alpha=0.75, label="GCN degree-only")
    plt.scatter(gin_y, gin_pred, alpha=0.75, label="GIN rich")
    plt.plot([0, 1], [0, 1], linestyle="--", label="perfect prediction")
    plt.axvspan(0.0, 0.30, alpha=0.08, label="seen during training")
    plt.axvspan(0.70, 1.0, alpha=0.08)
    plt.xlabel("True rewiring probability p")
    plt.ylabel("Predicted p")
    plt.title("Generalization to unseen WS rewiring probabilities")
    plt.legend()
    plt.tight_layout()
    pred_path = os.path.join(RESULTS_DIR, "unseen_p_predicted_vs_true.png")
    plt.savefig(pred_path, dpi=180)
    plt.close()

    names = ["Random Forest", "GCN degree-only", "GIN rich"]
    maes = [rf_metrics[0], gcn_metrics[0], gin_metrics[0]]

    plt.figure(figsize=(7, 5))
    plt.bar(names, maes)
    plt.ylabel("MAE on unseen p-range")
    plt.title("Held-out middle p-range generalization")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    bar_path = os.path.join(RESULTS_DIR, "unseen_p_mae_bar.png")
    plt.savefig(bar_path, dpi=180)
    plt.close()

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Unseen-p generalization for Watts-Strogatz parameter prediction\n")
        f.write("=" * 70 + "\n")
        f.write(f"Nodes per graph: {n_nodes}\n")
        f.write(f"WS neighborhood k: {k}\n")
        f.write(f"Graphs per p-value: {graphs_per_p}\n")
        f.write("Task: predict WS rewiring probability p from topology\n")
        f.write("Train/val p-ranges: [0.00, 0.30] and [0.70, 1.00]\n")
        f.write("Test p-range: (0.30, 0.70), unseen during training\n\n")

        f.write(f"Train graphs: {len(train_graphs)}\n")
        f.write(f"Validation graphs: {len(val_graphs)}\n")
        f.write(f"Test graphs: {len(test_graphs)}\n\n")

        f.write("Unseen-p test performance\n")
        f.write("-" * 70 + "\n")
        f.write(f"Random Forest:     MAE={rf_metrics[0]:.4f}  RMSE={rf_metrics[1]:.4f}  R2={rf_metrics[2]:.4f}\n")
        f.write(f"GCN degree-only:   MAE={gcn_metrics[0]:.4f}  RMSE={gcn_metrics[1]:.4f}  R2={gcn_metrics[2]:.4f}\n")
        f.write(f"GIN rich features: MAE={gin_metrics[0]:.4f}  RMSE={gin_metrics[1]:.4f}  R2={gin_metrics[2]:.4f}\n")

    print(f"Saved summary -> {summary_path}")
    print(f"Saved plot -> {pred_path}")
    print(f"Saved plot -> {bar_path}")

    print("\nDone.")
    print("\nPoster interpretation:")
    print("This tests whether models interpolate to unseen p-values rather than merely")
    print("memorizing examples from the same parameter range.")


if __name__ == "__main__":
    main()
