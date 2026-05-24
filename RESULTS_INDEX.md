# Results Index

This file lists the results that are useful for the report and explains what each
one supports. Use this instead of searching through every generated plot.

## Task A: Graph-Family Classification

Question:

Can models classify whether a graph was generated as Watts-Strogatz,
Barabasi-Albert, or random regular?

Main scripts:

- `tier1_classical/train.py`
- `tier2_gnn/train.py`
- `tier3_advanced/train.py`
- `tier3_advanced/analysis.py`

Main result summaries:

- `results/tier1/results_summary.txt`
- `results/tier2/results_summary.txt`
- `results/tier3/results_summary.txt`

Useful figures:

- `results/tier1/confusion_matrix_Logistic_Regression.png`
- `results/tier1/confusion_matrix_Random_Forest.png`
- `results/tier1/confusion_matrix_SVM_(RBF).png`
- `results/tier2/confusion_matrix_GCN.png`
- `results/tier2/confusion_matrix_GraphSAGE.png`
- `results/tier2/confusion_matrix_GAT.png`
- `results/tier3/confusion_matrix_GCN.png`
- `results/tier3/confusion_matrix_GraphSAGE.png`
- `results/tier3/confusion_matrix_GAT.png`
- `results/tier3/confusion_matrix_GIN.png`
- `results/tier3/tsne_embeddings.png`
- `results/tier3/ablation_bar.png`

Report claim supported:

Clean WS/BA/RR classification is near-perfect, so graph-family classification is
a useful sanity check but not the main difficulty of the project.

## Task A Robustness: Missing Edges

Question:

Does graph-family classification remain reliable when edges are removed?

Main script:

- `extras/robustness_noise.py`

Useful figures:

- `results/extras/robustness/accuracy_vs_noise.png`
- `results/extras/robustness/per_class_vs_noise.png`

Report claim supported:

Accuracy drops under edge removal. This shows that the models rely on real
structural information and that clean accuracy alone overstates reliability.

## Task B: Watts-Strogatz Hidden-Parameter Prediction

Question:

Can models predict the hidden Watts-Strogatz rewiring probability `p` from graph
topology?

Main script:

- `extras/make_taskB_actual_pdf_plots.py`

Main result summary:

- `results/extras/ws_parameter_regression/results_summary_poster_run.txt`

Useful tables:

- `results/extras/ws_parameter_regression/predicted_vs_true_actual_data.csv`

Useful figures:

- `results/extras/ws_parameter_regression/clean_p_prediction_stacked_poster.pdf`
- `results/extras/ws_parameter_regression/predicted_vs_true_poster.pdf`

Report claim supported:

The continuous hidden parameter `p` is recoverable from topology. Random Forest
on graph statistics is strongest on clean data, and rich-feature GIN also performs
well. Degree-only GCN performs worse.

Key numbers:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Random Forest | 0.0428 | 0.0612 | 0.9548 |
| GCN degree-only | 0.1590 | 0.2097 | 0.4685 |
| GIN rich features | 0.0680 | 0.0958 | 0.8890 |

## Task B Robustness: Missing Edges

Question:

Does `p` prediction remain reliable when edges are removed?

Main script:

- `extras/make_taskB_actual_pdf_plots.py`

Useful table:

- `results/extras/ws_parameter_regression/mae_vs_edge_removal_actual_data.csv`

Useful figure:

- `results/extras/ws_parameter_regression/mae_vs_edge_removal_poster.pdf`

Report claim supported:

Prediction error increases as edges are removed. This confirms that the models
depend on topology and that missing structural information limits reliability.

## Task B Generalization: Unseen p Range

Question:

Can models trained on low and high rewiring probabilities generalize to the
unseen middle range?

Main script:

- `extras/make_taskB_actual_pdf_plots.py`

Main result summary:

- `results/extras/ws_unseen_p_generalization/results_summary_poster_run.txt`

Useful tables:

- `results/extras/ws_unseen_p_generalization/unseen_p_metrics_actual_data.csv`
- `results/extras/ws_unseen_p_generalization/unseen_p_predicted_vs_true_actual_data.csv`

Useful figures:

- `results/extras/ws_unseen_p_generalization/unseen_p_mae_bar_poster.pdf`
- `results/extras/ws_unseen_p_generalization/unseen_p_predicted_vs_true_poster.pdf`

Report claim supported:

Generalization to unseen `p` ranges is difficult. The negative `R2` values show
that clean test performance inside the training distribution does not guarantee
interpolation to unseen structural regimes.

Key numbers:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Random Forest | 0.1840 | 0.2098 | -2.4745 |
| GCN degree-only | 0.1627 | 0.1995 | -2.1433 |
| GIN rich features | 0.2507 | 0.2735 | -4.9054 |

## Optional / Secondary Results

These are useful if there is space, but they are not essential for the main
report story.

- `results/poster_report/1_dataset_overview.png`
- `results/poster_report/2_radar_chart.png`
- `results/poster_report/3_tsne_improved.png`
- `results/poster_report/4_all_models_bar.png`
- `results/poster_report/5_feature_violins.png`
- `results/poster_report/6_feature_heatmap.png`
- `results/extras/interpolation/decision_boundaries.png`
- `results/extras/interpolation/confidence_vs_p.png`
- `results/extras/self_supervised_pretraining/robustness_pretrained_vs_scratch.png`

These can support background or discussion, but the report should not become too
plot-heavy. Use only figures that directly support the argument.
