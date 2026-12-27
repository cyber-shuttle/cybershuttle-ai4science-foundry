#!/bin/bash
#SBATCH --job-name=fcn-a6
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# ---------------------------------------------------------------------------
# Assignment 6: unperturbed rollouts from every usable start in the 2018 bundle
# (35 starts, 6 h apart), then CPU diagnostics on the saved fields.
# SUBMIT FROM THE EXPERIMENT FOLDER:
#   cd ~/scratch/foundry-ens/experiments/fourcastnet-ic-ensemble   (or the new PR folder)
#   sbatch --account=coc slurm/run_a6.sbatch
# Same prerequisites as run_ensemble.sbatch (PR #48 environment, pinned clone, patched config).
# Expected: about 35 rollouts of 6 to 39 steps, roughly 10 to 15 minutes on a V100.
# ---------------------------------------------------------------------------
set -eo pipefail

REPO="$SLURM_SUBMIT_DIR"
FOURCASTNET_REPO="${FOURCASTNET_REPO:-$HOME/FourCastNet}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$HOME/scratch/fcn-artifacts}"
WEIGHTS="$ARTIFACT_ROOT/ccai_demo/model_weights/FCN_weights_v0/backbone.ckpt"
OUTPUT_DIR="$HOME/scratch/fcn-a6-${SLURM_JOB_ID}"
mkdir -p "$OUTPUT_DIR" "$REPO/logs" "$REPO/outputs_a6"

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

echo "=== Job ${SLURM_JOB_ID} on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "experiment repo commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "FourCastNet commit:     $ACTUAL_COMMIT"
python -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "ERROR: CUDA not available (wrong GPU type?)" >&2; exit 1; }
python -c "import h5py; print('h5py', h5py.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

cd "$FOURCASTNET_REPO"
python "$REPO/scripts/multi_ic_inference.py" \
  --fourcastnet-repo "$FOURCASTNET_REPO" --weights "$WEIGHTS" --out-dir "$OUTPUT_DIR"
cd "$REPO"

python scripts/a6_diagnostics.py --results-dir "$OUTPUT_DIR" \
  --paper-csv reference/paper_z500_acc_approx.csv --out-dir "$OUTPUT_DIR"

# ic0_fields.npz is about 660 MB and stays on scratch. Everything else comes back.
cp "$OUTPUT_DIR"/multi_ic.npz "$OUTPUT_DIR"/multi_ic.json "$OUTPUT_DIR"/paths.json \
   "$OUTPUT_DIR"/a6_summary.md "$OUTPUT_DIR"/a6_summary.csv "$OUTPUT_DIR"/*.png "$REPO/outputs_a6/"
echo "=== Done at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
