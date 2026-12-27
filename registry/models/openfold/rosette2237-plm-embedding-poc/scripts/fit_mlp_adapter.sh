#!/bin/bash
#SBATCH -J plmpoc-mlp
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00|gpu-a100|gpu-l40s|gpu-v100
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o results/logs/%x-%j.out
# GPU job (follow-up): nonlinear ESM-2 650M -> ESM-1b adapter; run after embed_and_fit.sh.
# - Output: $POC_DATA/emb/esm2_650m_mlp_adapter/ (SoloSeq input for run_arm.sh task 18), results/adapter_metrics_mlp.json
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/fit_mlp_adapter.sh
set -eo pipefail
source scripts/config.sh
require "$POC_DATA/adapter/esm2_650m_ridge.pt" "$POC_DATA/adapter/esm2_t33_650M_UR50D_train.pt"
activate_env
echo "host=$(hostname)"
provenance
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python scripts/fit_mlp_adapter.py
