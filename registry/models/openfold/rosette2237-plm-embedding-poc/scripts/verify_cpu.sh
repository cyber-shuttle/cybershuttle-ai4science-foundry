#!/bin/bash
#SBATCH -J plmpoc-verify-cpu
#SBATCH -p ice-cpu
#SBATCH -N 1 -n 1 -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o results/logs/verification/%x-%j.out
# CPU job: re-run the CPU steps of the pipeline with the current code and compare with the original outputs.
#   1. unit tests (tests/)
#   2. prepare_inputs.py into $VERIFY_ROOT/prep (cached wwPDB snapshot and reference embeddings, no download)
#   3. score.py + adapter_diagnostics.py + analyze.py on the original predictions into $VERIFY_ROOT/analysis
#   4. verify_results.py --data --weights: committed results vs every large file on disk (checksums)
# - Writes only under $VERIFY_ROOT (default $POC_ROOT/verify) and results/verification/*.json; the original
#   inputs, predictions and results are read, never written.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/verify_cpu.sh
set -o pipefail
source scripts/config.sh || exit 1
activate_env
provenance
V=${VERIFY_ROOT:-$POC_ROOT/verify}
ORIG=$POC_DATA
STATUS=0
step() { echo; echo "== $*"; }

step "1. unit tests"
python -m unittest discover -s tests -v || STATUS=1

step "2. prepare_inputs.py -> $V/prep"
rm -rf "$V/prep" && mkdir -p "$V/prep/data/adapter" "$V/prep/results"
ln -s "$ORIG/adapter/pdb_seqres.txt" "$V/prep/data/adapter/pdb_seqres.txt"
ln -s "$ORIG/adapter/reference_esm1b" "$V/prep/data/adapter/reference_esm1b"
POC_DATA=$V/prep/data POC_RESULTS=$V/prep/results python scripts/prepare_inputs.py \
    && python scripts/compare_outputs.py prep "$V/prep" || STATUS=1

step "3. score.py, adapter_diagnostics.py, analyze.py -> $V/analysis"
rm -rf "$V/analysis" && mkdir -p "$V/analysis/results"
for f in poc_manifest.tsv msa_stats.tsv adapter_metrics.json adapter_metrics_mlp.json; do cp "results/$f" "$V/analysis/results/"; done
{ POC_RESULTS=$V/analysis/results python scripts/score.py \
    && POC_RESULTS=$V/analysis/results python scripts/adapter_diagnostics.py \
    && POC_RESULTS=$V/analysis/results python scripts/analyze.py > "$V/analysis/analyze.out" \
    && python scripts/compare_outputs.py analysis "$V/analysis"; } || STATUS=1

step "4. committed results vs files on disk"
python scripts/verify_results.py --data --weights || STATUS=1

step "done: status $STATUS"
exit $STATUS
