#!/bin/bash
#SBATCH --job-name=poseidon-darcy-adapter
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm_%j.out

set -euo pipefail
export HF_HOME="$HOME/scratch/hf-cache"
export TORCH_HOME="$HOME/scratch/torch-cache"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/scratch/conda-envs/poseidon-poc"

python adapt_darcy_poseidon.py --num-samples 8 --finetune-steps 20 --output-json results/poseidon_darcy_metrics.json
