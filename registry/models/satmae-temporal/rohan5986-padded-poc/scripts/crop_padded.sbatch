#!/bin/bash
#SBATCH --job-name=satmae-temporal-crop-padded
#SBATCH -A coc
#SBATCH -p coc-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/crop_padded_%j.out
#SBATCH --error=logs/crop_padded_%j.err

set -euo pipefail
RECIPE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$RECIPE_DIR"
mkdir -p logs
# shellcheck source=ice_env.sh
source "$RECIPE_DIR/scripts/ice_env.sh"
ice_activate_satmae

INFERENCE_DIR="${INFERENCE_DIR:-$RECIPE_DIR/../rohan5986-inference-classification}"
PREPARE="$INFERENCE_DIR/scripts/satmae_temporal_prepare_csv.py"
if [[ ! -f "$PREPARE" ]]; then
  echo "missing $PREPARE — check out the inference recipe (PR #38) as a sibling directory" >&2
  exit 1
fi

PAD_ROOT="$SATMAE_TEMPORAL_WORKDIR/data/padded"
mkdir -p "$PAD_ROOT"

python "$RECIPE_DIR/scripts/crop_fmow_padded.py" \
  --val-root "$SATMAE_TEMPORAL_WORKDIR/data/fmow/val" \
  --out-root "$PAD_ROOT/fmow/val" \
  --pad-context \
  --resize 224 \
  --overwrite \
  --workers "${SLURM_CPUS_PER_TASK:-8}"

python "$PREPARE" \
  --csv "$SATMAE_TEMPORAL_WORKDIR/data/val_62classes.csv" \
  --data-root "$PAD_ROOT" \
  --out "$PAD_ROOT/val_prepared.csv" \
  --subset-out "$PAD_ROOT/val_subset500.csv" \
  --subset-size 500 \
  --seed 0
