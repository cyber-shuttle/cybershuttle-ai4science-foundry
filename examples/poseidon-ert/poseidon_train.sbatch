#!/bin/bash
#SBATCH --job-name=poseidon-ert
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=poseidon-ert-%j.out
#SBATCH --error=poseidon-ert-%j.err

set -euo pipefail

module load python/3.10.10
source "$HOME/scratch/envs/poseidon-ert/bin/activate"

cd "$(dirname "$0")"

export HF_HOME="$HOME/scratch/hf-cache"
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4

python scripts/poseidon_ert.py \
  --split "${SPLIT:-random}" \
  --epochs "${EPOCHS:-20}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --lr "${LR:-5e-5}" \
  --workers "${WORKERS:-2}"
