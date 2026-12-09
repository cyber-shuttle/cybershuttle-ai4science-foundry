#!/bin/bash
#SBATCH --job-name=dimenet_ablation
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/ablation_gpu_%j.log

module load anaconda3
conda activate dimenet-env
export PIP_CACHE_DIR=$HOME/scratch/pip_cache
export TORCH_HOME=$HOME/scratch/torch_cache

nvidia-smi
python benchmark_ablation.py
