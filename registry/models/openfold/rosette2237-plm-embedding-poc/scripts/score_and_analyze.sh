#!/bin/bash
#SBATCH -J plmpoc-score
#SBATCH -p ice-cpu
#SBATCH -N 1 -n 1 -c 4
#SBATCH --mem=32G
#SBATCH -t 00:25:00
#SBATCH -o results/logs/%x-%j.out
# CPU job: score every arm against the experimental structures, then summarize, plot and check the results.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/score_and_analyze.sh
set -eo pipefail
source scripts/config.sh
require "$POC_RUNS" "$POC_RESULTS/poc_manifest.tsv" "$POC_RESULTS/msa_stats.tsv"
activate_env
provenance
python scripts/score.py                 # metrics.csv
python scripts/adapter_diagnostics.py   # adapter_diagnostics.json (needs ~6 GB RAM; too big for a login node)
python scripts/analyze.py               # summary.json, figures/*.png
python scripts/verify_results.py        # consistency checks of the outputs above (exit 1 on failure)
