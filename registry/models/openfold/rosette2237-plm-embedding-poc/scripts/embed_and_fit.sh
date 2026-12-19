#!/bin/bash
#SBATCH -J plmpoc-embed
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00|gpu-a100|gpu-l40s|gpu-v100
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -o results/logs/%x-%j.out
# GPU job: PLM embeddings, ESM-2 -> ESM-1b adapters, SoloSeq input dirs, MSA depth statistics.
# - Any NVIDIA GPU with >= 16 GB: ESM runs in full FP32 (PyTorch's default, no TF32), so the GPU type only
#   changes rounding; OpenFold itself (run_arm.sh) stays on H100/H200 like the inference recipe.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/embed_and_fit.sh
set -eo pipefail
source scripts/config.sh
require "$POC_DATA/fasta/all181" "$POC_DATA/adapter/train.fasta" "$POC_RESULTS/poc_manifest.tsv"
activate_env
echo "host=$(hostname)"
provenance
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python scripts/embed.py         # ESM-1b + ESM-2 35M/150M/650M/3B: 181 test chains + 2,000 training chains
python scripts/fit_adapter.py   # ridge ESM-2 -> ESM-1b; writes $POC_DATA/emb/<arm>/<tag>/<tag>.pt
python scripts/msa_stats.py     # n_seq and n_eff (80% identity) of the 109 full MSAs
