#!/bin/bash
#SBATCH --job-name=fcn-a6-shift
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# ---------------------------------------------------------------------------
# Assignment 6, E4: re-normalize channel 15 and rerun the start-0 rollout for five
# values of f (about 1 minute of GPU time), then regenerate the E1 to E3 summary from the
# saved multi-start run. SUBMIT FROM THE EXPERIMENT FOLDER:
#   cd ~/scratch/foundry-ens/experiments/fourcastnet-ic-ensemble
#   sbatch --account=coc slurm/run_a6_shift.sbatch
# Needs the output directory of the multi-start job (default: job 7655329) on scratch.
# ---------------------------------------------------------------------------
set -eo pipefail

REPO="$SLURM_SUBMIT_DIR"
FOURCASTNET_REPO="${FOURCASTNET_REPO:-$HOME/FourCastNet}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$HOME/scratch/fcn-artifacts}"
MULTI_IC_DIR="${MULTI_IC_DIR:-$HOME/scratch/fcn-a6-7655329}"
WEIGHTS="$ARTIFACT_ROOT/ccai_demo/model_weights/FCN_weights_v0/backbone.ckpt"
OUTPUT_DIR="$HOME/scratch/fcn-a6-shift-${SLURM_JOB_ID}"
mkdir -p "$OUTPUT_DIR" "$REPO/logs" "$REPO/outputs_a6"

PINNED_COMMIT=93360c1720a9f97aabf970689f21c9fad8737788
ACTUAL_COMMIT="$(git -C "$FOURCASTNET_REPO" rev-parse HEAD 2>/dev/null || echo missing)"
if [ "$ACTUAL_COMMIT" != "$PINNED_COMMIT" ]; then
  echo "ERROR: $FOURCASTNET_REPO is at $ACTUAL_COMMIT, expected $PINNED_COMMIT." >&2; exit 1
fi
if ! grep -q "inf_data_path: .*fcn-artifacts" "$FOURCASTNET_REPO/config/AFNO.yaml"; then
  echo "ERROR: config/AFNO.yaml has not been patched. Run scripts/configure_paths.py first." >&2; exit 1
fi
if [ ! -f "$MULTI_IC_DIR/multi_ic.npz" ] || [ ! -f "$MULTI_IC_DIR/ic0_fields.npz" ]; then
  echo "ERROR: $MULTI_IC_DIR does not hold the multi-start outputs." >&2; exit 1
fi

module purge
module load miniforge
module load miniforge
module load miniforge      # repeated on PACE-ICE to override the default anaconda module
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fourcastnet-inference

export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export PYTHONPATH="$FOURCASTNET_REPO:${PYTHONPATH:-}"

echo "=== Job ${SLURM_JOB_ID} on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "experiment repo commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "FourCastNet commit:     $ACTUAL_COMMIT"
python -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "ERROR: CUDA not available (wrong GPU type?)" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

cd "$FOURCASTNET_REPO"
python "$REPO/scripts/a6_shift_test.py" \
  --fourcastnet-repo "$FOURCASTNET_REPO" --weights "$WEIGHTS" --out-dir "$OUTPUT_DIR" \
  --reference "$MULTI_IC_DIR/multi_ic.npz" --paper-csv "$REPO/reference/paper_z500_acc_approx.csv"
cd "$REPO"

python scripts/a6_diagnostics.py --results-dir "$MULTI_IC_DIR" \
  --paper-csv reference/paper_z500_acc_approx.csv --out-dir outputs_a6 > "$OUTPUT_DIR/diagnostics_stdout.txt"

cp "$OUTPUT_DIR"/a6_shift.npz "$OUTPUT_DIR"/a6_shift.json "$OUTPUT_DIR"/a6_shift_summary.md \
   "$OUTPUT_DIR"/a6_shift.png "$REPO/outputs_a6/"
echo "=== Done at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
