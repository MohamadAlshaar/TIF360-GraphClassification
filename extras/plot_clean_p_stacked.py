import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
DATA_PATH = "results/extras/ws_parameter_regression/predicted_vs_true_actual_data.csv"
OUT_DIR = "results/extras/ws_parameter_regression"
FIG_DIR = "figures"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_PDF = os.path.join(OUT_DIR, "clean_p_prediction_stacked_poster.pdf")
OUT_PNG = os.path.join(OUT_DIR, "clean_p_prediction_stacked_poster.png")

# ------------------------------------------------------------
# Load actual prediction data
# ------------------------------------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nMissing actual prediction data:\n  {DATA_PATH}\n\n"
        "Run this first:\n"
        "  python3 extras/make_taskB_actual_pdf_plots.py\n"
    )

data = np.genfromtxt(DATA_PATH, delimiter=",", names=True)

true_p = data["true_p"]

models = [
    ("Random Forest", "Random_Forest"),
    ("GCN degree-only", "GCN_degreeonly"),
    ("GIN rich features", "GIN_rich"),
]

# Handle column-name variations from np.genfromtxt
available = data.dtype.names

def get_col(possible_names):
    for name in possible_names:
        if name in available:
            return data[name]
    raise KeyError(f"None of these columns found: {possible_names}\nAvailable: {available}")

preds = {
    "Random Forest": get_col(["Random_Forest", "RandomForest", "Random_Forest_"]),
    "GCN degree-only": get_col(["GCN_degreeonly", "GCN_degree_only", "GCN_degreeonly_"]),
    "GIN rich features": get_col(["GIN_rich", "GIN_rich_features", "GIN_rich_"]),
}

colors = {
    "Random Forest": "#2878B8",
    "GCN degree-only": "#D97836",
    "GIN rich features": "#2E8B57",
}

# ------------------------------------------------------------
# Plot style
# ------------------------------------------------------------
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 19,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "axes.linewidth": 1.5,
    "grid.linewidth": 1.0,
})

# ------------------------------------------------------------
# Stacked subplots
# ------------------------------------------------------------
fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(8.2, 12.0),
    sharex=True,
    sharey=True,
)

fig.suptitle(
    "Hidden-parameter prediction on clean WS graphs",
    fontsize=24,
    fontweight="bold",
    y=0.985,
)

for ax, (label, _) in zip(axes, models):
    pred = preds[label]
    mae = mean_absolute_error(true_p, pred)
    r2 = r2_score(true_p, pred)

    ax.scatter(
        true_p,
        pred,
        s=48,
        alpha=0.72,
        color=colors[label],
        edgecolors="none",
        label=label,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=2.5,
        color="#1F2933",
        label="perfect prediction",
    )

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.35)

    ax.set_title(
        f"{label}: MAE = {mae:.3f}, $R^2$ = {r2:.3f}",
        fontsize=19,
        fontweight="bold",
        pad=8,
    )

    ax.set_ylabel("Predicted $p$", fontweight="bold")

    leg = ax.legend(loc="upper left", frameon=True)
    for text in leg.get_texts():
        text.set_fontweight("bold")

axes[-1].set_xlabel("True rewiring probability $p$", fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.965])

fig.savefig(OUT_PDF, bbox_inches="tight")
fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
plt.close(fig)

# Copy to figures folder for LaTeX
import shutil
shutil.copy2(OUT_PDF, os.path.join(FIG_DIR, "clean_p_prediction_stacked_poster.pdf"))
shutil.copy2(OUT_PNG, os.path.join(FIG_DIR, "clean_p_prediction_stacked_poster.png"))

print("Saved:")
print(f"  {OUT_PDF}")
print(f"  {OUT_PNG}")
print(f"  {FIG_DIR}/clean_p_prediction_stacked_poster.pdf")
print(f"  {FIG_DIR}/clean_p_prediction_stacked_poster.png")
