#!/bin/bash
#SBATCH --job-name=dnabert2-1000
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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
    --output_dir trial-1000steps \
    --model_max_length 512 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 3e-5 \
    --max_steps 1000 \
    --logging_steps 100 \
    --evaluation_strategy steps \
    --eval_steps 200 \
    --save_strategy no \
    --load_best_model_at_end False \
    --save_model True \
    --eval_and_save_results False \
    --report_to none \
    --fp16 True
