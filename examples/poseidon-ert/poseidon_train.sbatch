#!/bin/bash
#SBATCH --job-name=poseidon-train
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/poseidon-train-%j.out
#SBATCH --error=logs/poseidon-train-%j.err

module load python/3.10.10
source "$HOME/scratch/envs/poseidon-ert/bin/activate"

cd "$HOME/scratch/assignment6-research"
export HF_HOME="$HOME/scratch/hf-cache"
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4

python scripts/poseidon_ert.py --epochs 20 --batch-size 4 --lr 5e-5 --workers 2
