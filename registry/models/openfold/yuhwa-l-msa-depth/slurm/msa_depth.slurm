#!/bin/bash
#SBATCH --job-name=openfold-msa-depth
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:a100:1
# Same card as the full-MSA baseline (job 6886502), so times are comparable.
#SBATCH --constraint=A100-40GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=openfold-msa-depth-%j.out

# MSA-depth sweep for the five proteins (about 30 minutes on one A100).
# Submit from this folder (registry/models/openfold/yuhwa-l-msa-depth):
#   sbatch slurm/msa_depth.slurm
# Results: runs/a100-<job ID>/. Set DEPTHS or RECIPE_DIR as for scripts/run_msa_depth.sh.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
./scripts/run_msa_depth.sh 9OUF_A 6KWC_1 9Q5U_A 9NXH_A 9LB7_A
