#!/bin/bash
#SBATCH --job-name=fcn-ic-ens
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.err

# ---------------------------------------------------------------------------
# FourCastNet initial-condition-perturbation ensemble, one noise level per array task.
# SUBMIT FROM THE EXPERIMENT FOLDER (the one containing slurm/ and scripts/):
#   cd ~/scratch/foundry/experiments/fourcastnet-ic-ensemble
#   sbatch --account=<acct> slurm/run_ensemble.sbatch
#
# Array task -> (noise level, members):
#   0 -> 0.00 (1 member, the unperturbed control, must match job 6205007)
#   1 -> 0.01 (20 members)   2 -> 0.05 (20)   3 -> 0.10 (20)   4 -> 0.30 (20)
# Each member is one 40-state rollout (lead 0 h to 234 h), about 80 to 115 s on a V100.
#
# Prerequisites (README section 3): the PR #48 environment `fourcastnet-inference`,
# the artifacts in $ARTIFACT_ROOT, the pinned FourCastNet clone, and
# scripts/configure_paths.py already run ONCE on the login node. It is not run
# here because five array tasks would race to rewrite the same config/AFNO.yaml.
# No `set -u`: conda's activate scripts reference unset variables.
# ---------------------------------------------------------------------------

set -eo pipefail

LEVELS=(0 0.01 0.05 0.1 0.3)
MEMBERS=(1 20 20 20 20)
LEVEL="${LEVELS[$SLURM_ARRAY_TASK_ID]}"
N="${MEMBERS[$SLURM_ARRAY_TASK_ID]}"

REPO="$SLURM_SUBMIT_DIR"
FOURCASTNET_REPO="${FOURCASTNET_REPO:-$HOME/FourCastNet}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$HOME/scratch/fcn-artifacts}"
WEIGHTS="$ARTIFACT_ROOT/ccai_demo/model_weights/FCN_weights_v0/backbone.ckpt"
OUTPUT_DIR="$HOME/scratch/fcn-ens-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$OUTPUT_DIR" "$REPO/logs" "$REPO/outputs"

PINNED_COMMIT=93360c1720a9f97aabf970689f21c9fad8737788
ACTUAL_COMMIT="$(git -C "$FOURCASTNET_REPO" rev-parse HEAD 2>/dev/null || echo missing)"
if [ "$ACTUAL_COMMIT" != "$PINNED_COMMIT" ]; then
  echo "ERROR: $FOURCASTNET_REPO is at $ACTUAL_COMMIT, expected $PINNED_COMMIT." >&2
  exit 1
fi
if ! grep -q "inf_data_path: .*fcn-artifacts" "$FOURCASTNET_REPO/config/AFNO.yaml"; then
  echo "ERROR: config/AFNO.yaml has not been patched. Run scripts/configure_paths.py on the login node first." >&2
  exit 1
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

echo "=== Array job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "noise level=$LEVEL members=$N"
echo "experiment repo commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "FourCastNet commit:     $ACTUAL_COMMIT"
python -c "import torch,numpy; print('torch',torch.__version__,'numpy',numpy.__version__,'cuda',torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

GPU_CSV="$REPO/logs/gpu_usage_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -lms 1000 > "$GPU_CSV" &
SMI_PID=$!

cd "$FOURCASTNET_REPO"
python "$REPO/scripts/ensemble_inference.py" \
  --fourcastnet-repo "$FOURCASTNET_REPO" \
  --weights "$WEIGHTS" \
  --out-dir "$OUTPUT_DIR" \
  --level "$LEVEL" --members "$N" --seed0 1000 --ic 0
cd "$REPO"
kill "$SMI_PID" 2>/dev/null || true

# Only the small summary files come back into the repo; per-member fields were never written.
cp "$OUTPUT_DIR"/ensemble_L*_N*.npz "$OUTPUT_DIR"/ensemble_L*_N*.json "$REPO/outputs/"
echo "=== Done at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
