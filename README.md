# Graph Structure Classification

This project studies what can be learned from graph topology alone. The original
task is graph-family classification: distinguish Watts-Strogatz (WS),
Barabasi-Albert (BA), and random regular (RR) graphs from structure. This is used
as a controlled sanity check. The project then extends the question to harder
tests: robustness to missing edges and prediction of the hidden Watts-Strogatz
rewiring probability `p`.

## Main Story For The Report

Clean WS/BA/RR classification is almost solved by both classical graph statistics
and graph neural networks. This shows that the synthetic graph families have
strong structural fingerprints.

The more meaningful question is what happens beyond easy classification:

1. Do models remain reliable when graph information is incomplete?
2. Can models recover a hidden generative parameter from topology?
3. Do models generalize to rewiring-probability ranges that were not seen during
   training?

The central conclusion is that graph topology contains information beyond class
labels, but robustness and generalization depend strongly on the chosen features
and evaluation setting.

## Project Structure

- `data/simulate_graphs.py`
  Graph generators used throughout the project.
- `tier1_classical/`
  Classical ML on graph-level statistics.
- `tier2_gnn/`
  Degree-only graph neural networks.
- `tier3_advanced/`
  Rich-feature graph neural networks and embedding analysis.
- `extras/robustness_noise.py`
  Task A edge-removal robustness experiment.
- `extras/make_taskB_actual_pdf_plots.py`
  Main Task B parameter-prediction experiments and poster/report figures.
- `results/`
  Generated summaries, figures, model weights, and CSV result tables.

## Data

Task A uses synthetic graph-family classification:

- 900 balanced graphs for the GNN experiments
- 300 WS, 300 BA, and 300 RR graphs
- 100 nodes per graph
- Labels: WS, BA, or RR

Task B uses Watts-Strogatz hidden-parameter prediction:

- 900 WS graphs
- 100 nodes per graph
- Target: rewiring probability `p` in `[0, 1]`
- Split: 630 train, 135 validation, 135 test

Unseen-`p` generalization uses:

- WS graphs with `k = 6`
- train/validation on `p <= 0.30` and `p >= 0.70`
- test on the unseen middle range `0.30 < p < 0.70`

## Models

Task A compares three model tiers:

- Tier 1: Logistic Regression, Random Forest, and SVM on graph-level statistics.
- Tier 2: GCN, GraphSAGE, and GAT using normalized node degree only.
- Tier 3: GCN, GraphSAGE, GAT, and GIN using richer node features.

The Tier 3 node features are:

- normalized node degree
- local clustering coefficient
- normalized triangle count
- normalized core number

Task B compares:

- Random Forest on graph-level statistics
- GCN with degree-only node features
- GIN with richer structural node features

## How To Reproduce The Main Results

Run commands from the project root:

```bash
cd "/Users/mareiinn/Desktop/Project ANN"
```

Install dependencies if needed:

```bash
python3 -m pip install -r requirements.txt
```

Run Task A classification:

```bash
python3 tier1_classical/train.py
python3 tier2_gnn/train.py
python3 tier3_advanced/train.py
python3 tier3_advanced/analysis.py
```

Run Task A robustness:

```bash
python3 extras/robustness_noise.py
```

Run Task B parameter prediction and unseen-`p` generalization:

```bash
python3 extras/make_taskB_actual_pdf_plots.py
```

Or run the complete report-oriented pipeline:

```bash
bash run_report_results.sh
```

The Task B script regenerates the poster/report-ready PDFs and CSV tables for:

- clean `p` prediction
- MAE under edge removal
- unseen-`p` generalization

## Main Result Files

Classification summaries:

- `results/tier1/results_summary.txt`
- `results/tier2/results_summary.txt`
- `results/tier3/results_summary.txt`

Task A robustness:

- `results/extras/robustness/accuracy_vs_noise.png`
- `results/extras/robustness/per_class_vs_noise.png`

Task B clean parameter prediction:

- `results/extras/ws_parameter_regression/results_summary_poster_run.txt`
- `results/extras/ws_parameter_regression/predicted_vs_true_actual_data.csv`
- `results/extras/ws_parameter_regression/predicted_vs_true_poster.pdf`
- `results/extras/ws_parameter_regression/clean_p_prediction_stacked_poster.pdf`

Task B robustness:

- `results/extras/ws_parameter_regression/mae_vs_edge_removal_actual_data.csv`
- `results/extras/ws_parameter_regression/mae_vs_edge_removal_poster.pdf`

Task B unseen-`p` generalization:

- `results/extras/ws_unseen_p_generalization/results_summary_poster_run.txt`
- `results/extras/ws_unseen_p_generalization/unseen_p_metrics_actual_data.csv`
- `results/extras/ws_unseen_p_generalization/unseen_p_predicted_vs_true_actual_data.csv`
- `results/extras/ws_unseen_p_generalization/unseen_p_mae_bar_poster.pdf`
- `results/extras/ws_unseen_p_generalization/unseen_p_predicted_vs_true_poster.pdf`

See `RESULTS_INDEX.md` for a report-oriented list of figures, tables, and the
claim each result supports.

## Key Numbers For The Report

Task A classification:

- Tier 1: all classical models reach `accuracy = 1.0000`, `macro-F1 = 1.0000`.
- Tier 2: GCN `0.9852`, GraphSAGE `1.0000`, GAT `0.9926`.
- Tier 3: all rich-feature GNNs reach `accuracy = 1.0000`, `macro-F1 = 1.0000`.

Task B clean `p` prediction:

- Random Forest: `MAE = 0.0428`, `R2 = 0.9548`.
- GCN degree-only: `MAE = 0.1590`, `R2 = 0.4685`.
- GIN rich features: `MAE = 0.0680`, `R2 = 0.8890`.

Task B unseen-`p` generalization:

- Random Forest: `MAE = 0.1840`, `R2 = -2.4745`.
- GCN degree-only: `MAE = 0.1627`, `R2 = -2.1433`.
- GIN rich features: `MAE = 0.2507`, `R2 = -4.9054`.

## Notes For Writing

Do not present the project as only "we classified three graph types". That makes
the work sound too easy. The stronger framing is:

> We first show that graph-family classification is a solved sanity check on the
> synthetic data. We then use robustness tests and hidden-parameter prediction to
> ask whether models learn meaningful structural information beyond class labels.

Also be careful with these claims:

- Do not claim GNNs are always better than classical ML. Random Forest is very
  strong for hidden-parameter prediction.
- Do not claim clean classification proves deep learning is necessary. Classical
  graph statistics already solve Task A.
- Do not claim unseen-`p` generalization is solved. The negative `R2` values show
  that this is a limitation.
