#!/bin/bash
#SBATCH --job-name=satmae-temporal-subset-padded
#SBATCH -A coc
#SBATCH -p coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/subset_padded_%j.out
#SBATCH --error=logs/subset_padded_%j.err

set -euo pipefail
RECIPE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$RECIPE_DIR"
mkdir -p logs
# shellcheck source=ice_env.sh
source "$RECIPE_DIR/scripts/ice_env.sh"
ice_activate_satmae

INFERENCE_DIR="${INFERENCE_DIR:-$RECIPE_DIR/../rohan5986-inference-classification}"
EVAL="$INFERENCE_DIR/scripts/satmae_temporal_evaluate.py"
if [[ ! -f "$EVAL" ]]; then
  echo "missing $EVAL — check out the inference recipe (PR #38) as a sibling directory" >&2
  exit 1
fi

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) tag=subset_padded"
nvidia-smi > "logs/subset_padded_${SLURM_JOB_ID}_nvidia-smi.txt" || true
python - <<'PY' | tee "logs/subset_padded_${SLURM_JOB_ID}_versions.txt"
import sys
import torch, timm, torchvision
print("python", sys.version.split()[0])
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("timm", timm.__version__)
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

PAD_ROOT="$SATMAE_TEMPORAL_WORKDIR/data/padded"
OUT_DIR="$SATMAE_TEMPORAL_WORKDIR/results/subset500-padded"
mkdir -p "$OUT_DIR"

START=$(date +%s)
python "$EVAL" \
  --csv "$PAD_ROOT/val_prepared.csv" \
  --eval-csv "$PAD_ROOT/val_subset500.csv" \
  --checkpoint "$SATMAE_TEMPORAL_WORKDIR/weights/finetune_fmow_temporal.pth" \
  --code-dir "$SATMAE_CODE_DIR" \
  --out-dir "$OUT_DIR" \
  --batch-size 8 \
  --num-workers 8 \
  --seed 0
END=$(date +%s)
echo "wall_seconds=$((END-START))" | tee "logs/subset_padded_${SLURM_JOB_ID}_walltime.txt"

sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,MaxVMSize,State,ExitCode \
  > "logs/subset_padded_${SLURM_JOB_ID}_sacct.txt" || true
