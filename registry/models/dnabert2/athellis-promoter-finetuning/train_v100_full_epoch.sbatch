#!/bin/bash
#SBATCH --job-name=dnabert2-full-epoch
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/full-epoch-%j.out
#SBATCH --error=logs/full-epoch-%j.err

set -e
cd "$SLURM_SUBMIT_DIR"

export TMPDIR="$PWD/.tmp"
export HF_HOME="$PWD/.hf-cache"
export PIP_CACHE_DIR="$PWD/.pip-cache"

"${DNABERT2_PYTHON:-$HOME/scratch/dnabert2/.conda-env/bin/python}" train.py \
    --model_name_or_path zhihan1996/DNABERT-2-117M \
    --data_path GUE/prom/prom_300_all \
    --kmer -1 \
    --output_dir trial-full-epoch \
    --model_max_length 512 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 3e-5 \
    --num_train_epochs 1 \
    --max_steps -1 \
    --logging_steps 500 \
    --evaluation_strategy steps \
    --eval_steps 2000 \
    --save_strategy steps \
    --save_steps 2000 \
    --save_total_limit 2 \
    --load_best_model_at_end True \
    --metric_for_best_model eval_matthews_correlation \
    --greater_is_better True \
    --save_model True \
    --eval_and_save_results False \
    --report_to none \
    --fp16 True
