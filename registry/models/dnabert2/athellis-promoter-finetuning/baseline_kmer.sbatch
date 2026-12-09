#!/bin/bash
#SBATCH --job-name=dnabert2-baseline
#SBATCH --account=coc
#SBATCH --partition=coc-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/baseline-%j.out
#SBATCH --error=logs/baseline-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

"${DNABERT2_PYTHON:-$HOME/scratch/dnabert2/.conda-env/bin/python}" baseline_kmer.py
