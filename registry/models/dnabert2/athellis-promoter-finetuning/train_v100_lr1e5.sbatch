#!/bin/bash
#SBATCH --job-name=dnabert2-lr1e5
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

export TMPDIR="$PWD/.tmp"
export HF_HOME="$PWD/.hf-cache"
export PIP_CACHE_DIR="$PWD/.pip-cache"

"${DNABERT2_PYTHON:-$HOME/scratch/dnabert2/.conda-env/bin/python}" train.py \
    --model_name_or_path zhihan1996/DNABERT-2-117M \
    --data_path GUE/prom/prom_300_all \
    --kmer -1 \
    --output_dir trial-lr1e5 \
    --model_max_length 512 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 1e-5 \
    --max_steps 100 \
    --logging_steps 10 \
    --evaluation_strategy steps \
    --eval_steps 100 \
    --save_strategy no \
    --load_best_model_at_end False \
    --save_model True \
    --eval_and_save_results False \
    --report_to none \
    --fp16 True
