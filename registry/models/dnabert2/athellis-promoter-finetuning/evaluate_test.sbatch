#!/bin/bash
#SBATCH --job-name=dnabert2-test
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/test-%j.out
#SBATCH --error=logs/test-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

export TMPDIR="$PWD/.tmp"
export HF_HOME="$PWD/.hf-cache"
export PIP_CACHE_DIR="$PWD/.pip-cache"

"${DNABERT2_PYTHON:-$HOME/scratch/dnabert2/.conda-env/bin/python}" evaluate_test.py
