# Report Handoff

This is the short guide for writing the report from the current project state.

## Core Story

The report should not be written as only a graph classification project. The
stronger story is:

1. Graph-family classification is the controlled starting point.
2. Clean WS/BA/RR classification is almost solved by both classical ML and GNNs.
3. Robustness to missing edges reveals that clean accuracy is not enough.
4. Hidden Watts-Strogatz parameter prediction is the harder structural task.
5. Generalization to unseen `p` ranges remains difficult.

Use this one-sentence summary:

> We first use synthetic graph-family classification as a sanity check, then test
> whether models learn meaningful graph structure by evaluating robustness to
> missing edges and prediction of the hidden Watts-Strogatz rewiring probability.

## Suggested Report Figure Set

Use only figures that support the argument. A clean report can use these:

1. Method/pipeline figure.
2. Task A classification summary or confusion matrices.
3. Task A robustness under edge removal.
4. Task B predicted-vs-true `p`.
5. Task B MAE under edge removal.
6. Task B unseen-`p` generalization.

Avoid filling the report with every generated plot. Extra figures can go in
appendix-style discussion only if the template/page limit allows it.

## Suggested Report Tables

Table 1: Dataset/task summary.

| Task | Graphs | Nodes | Target | Split/evaluation |
|---|---:|---:|---|---|
| Task A classification | 900 GNN graphs, balanced | 100 | WS/BA/RR class | accuracy, macro-F1 |
| Task A robustness | 150 test graphs | 100 | WS/BA/RR class | edge removal 0-50% |
| Task B parameter prediction | 900 WS graphs | 100 | rewiring probability `p` | MAE, RMSE, R2 |
| Task B unseen-`p` | 808 WS graphs | 100 | rewiring probability `p` | test on 0.30 < p < 0.70 |

Table 2: Task A model results.

Use:

- `results/tier1/results_summary.txt`
- `results/tier2/results_summary.txt`
- `results/tier3/results_summary.txt`

Table 3: Task B clean `p` prediction.

Use:

- `results/extras/ws_parameter_regression/results_summary_poster_run.txt`

Table 4: Task B unseen-`p` generalization.

Use:

- `results/extras/ws_unseen_p_generalization/results_summary_poster_run.txt`

## Claims To Make

- The three synthetic graph families are structurally distinguishable.
- Classical graph statistics are strong and interpretable for this controlled data.
- GNNs can learn useful graph representations, especially when given richer node
  features.
- Robustness tests are necessary because clean accuracy hides sensitivity to
  missing edges.
- Predicting `p` is a more informative task than only classifying graph family.
- Generalization to unseen `p` ranges is a limitation.

## Claims To Avoid

- Do not claim GNNs outperform classical methods overall.
- Do not claim deep learning is necessary for Task A.
- Do not claim the project solves real-world graph classification.
- Do not claim unseen-`p` generalization is good; the negative `R2` values show
  that it is weak.
- Do not mix old and new Task B summaries. Use `results_summary_poster_run.txt`
  for the poster/report numbers.

## Where To Find The Exact Outputs

Use `RESULTS_INDEX.md`. It maps each result file to the claim it supports.
