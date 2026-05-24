#!/usr/bin/env bash
set -euo pipefail

# Reproduce the report-oriented result files from the project root.
# Usage:
#   cd "/Users/mareiinn/Desktop/Project ANN"
#   bash run_report_results.sh

echo "== Project root =="
pwd

echo
echo "== Task A: Tier 1 classical ML =="
python3 tier1_classical/train.py

echo
echo "== Task A: Tier 2 degree-only GNNs =="
python3 tier2_gnn/train.py

echo
echo "== Task A: Tier 3 rich-feature GNNs =="
python3 tier3_advanced/train.py

echo
echo "== Task A: Tier 3 embedding analysis =="
python3 tier3_advanced/analysis.py

echo
echo "== Task A: robustness to missing edges =="
python3 extras/robustness_noise.py

echo
echo "== Task B: WS parameter prediction and unseen-p generalization =="
python3 extras/make_taskB_actual_pdf_plots.py

echo
echo "Done. Main outputs:"
echo "  results/tier1/results_summary.txt"
echo "  results/tier2/results_summary.txt"
echo "  results/tier3/results_summary.txt"
echo "  results/extras/robustness/accuracy_vs_noise.png"
echo "  results/extras/ws_parameter_regression/results_summary_poster_run.txt"
echo "  results/extras/ws_unseen_p_generalization/results_summary_poster_run.txt"
echo "See RESULTS_INDEX.md for figure/table locations."
