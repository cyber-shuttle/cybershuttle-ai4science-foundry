#!/bin/bash
#SBATCH -J plmpoc-score
#SBATCH -p ice-cpu
#SBATCH -N 1 -n 1 -c 4
#SBATCH --mem=32G
#SBATCH -t 00:25:00
#SBATCH -o results/logs/%x-%j.out
# CPU job: score every arm against the experimental structures, then summarize and plot.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/score_and_analyze.sh
set -eo pipefail
source scripts/config.sh
activate_env
python scripts/score.py                 # results/metrics.csv
python scripts/adapter_diagnostics.py   # results/adapter_diagnostics.json (needs ~6 GB RAM; too big for a login node)
python scripts/analyze.py               # results/summary.json, results/figures/*.png
