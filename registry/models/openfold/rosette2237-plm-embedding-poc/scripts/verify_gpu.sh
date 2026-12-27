#!/bin/bash
#SBATCH -J plmpoc-verify-gpu
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00|gpu-a100|gpu-l40s|gpu-v100
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o results/logs/verification/%x-%j.out
# GPU job: re-run the embedding and adapter steps with the current code and compare with the original outputs.
#   1. embed.py for ESM-1b and ESM-2 650M into $VERIFY_ROOT/embed (incl. the check against OpenFold's embeddings)
#   2. fit_adapter.py, fit_mlp_adapter.py, msa_stats.py on the original embeddings into $VERIFY_ROOT/fit
# - Inputs are symlinked from $POC_DATA and only read; outputs go to new files under $VERIFY_ROOT.
# - Any NVIDIA GPU with >= 16 GB. The originals ran on a V100 (embed, ridge) and an H200 (MLP); on another GPU
#   type embeddings and ridge maps differ by rounding only, and the MLP by SGD nondeterminism.
# - The OpenFold arms are re-run with run_arm.sh itself (see README.md, "Verification").
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/verify_gpu.sh
set -o pipefail
source scripts/config.sh || exit 1
activate_env
provenance
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
V=${VERIFY_ROOT:-$POC_ROOT/verify}
ORIG=$POC_DATA
STATUS=0
step() { echo; echo "== $*"; }

step "1. embed.py (ESM-1b, ESM-2 650M) -> $V/embed"
rm -rf "$V/embed" && mkdir -p "$V/embed/data/adapter" "$V/embed/results"
ln -s "$ORIG/fasta" "$V/embed/data/fasta"
ln -s "$ORIG/adapter/train.fasta" "$V/embed/data/adapter/train.fasta"
ln -s "$ORIG/adapter/reference_esm1b" "$V/embed/data/adapter/reference_esm1b"
POC_DATA=$V/embed/data POC_RESULTS=$V/embed/results python scripts/embed.py --models esm1b_t33_650M_UR50S esm2_t33_650M_UR50D \
    && python scripts/compare_outputs.py embed "$V/embed" || STATUS=1

step "2. fit_adapter.py, fit_mlp_adapter.py, msa_stats.py -> $V/fit"
rm -rf "$V/fit" && mkdir -p "$V/fit/data/adapter" "$V/fit/results"
ln -s "$ORIG/emb_raw" "$V/fit/data/emb_raw"
ln -s "$ORIG/msa_depth" "$V/fit/data/msa_depth"
for f in "$ORIG"/adapter/*_train.pt; do ln -s "$f" "$V/fit/data/adapter/"; done
cp results/poc_manifest.tsv "$V/fit/results/"
{ POC_DATA=$V/fit/data POC_RESULTS=$V/fit/results python scripts/fit_adapter.py \
    && POC_DATA=$V/fit/data POC_RESULTS=$V/fit/results python scripts/fit_mlp_adapter.py \
    && POC_DATA=$V/fit/data POC_RESULTS=$V/fit/results python scripts/msa_stats.py \
    && python scripts/compare_outputs.py fit "$V/fit"; } || STATUS=1

step "done: status $STATUS"
exit $STATUS
