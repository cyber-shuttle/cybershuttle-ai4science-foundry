#!/bin/bash
#SBATCH --job-name=astropt-a6
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/astropt_a6_%j.out
#SBATCH --error=logs/astropt_a6_%j.err

set -eo pipefail

module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)"
export PYTHONNOUSERSITE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
conda activate "$PROJ/env"
set -u
cd "$PROJ"

EMBEDDINGS_FILE="${EMBEDDINGS_FILE:-outputs/multitask_embeddings.npz}"
if [[ ! -f "$EMBEDDINGS_FILE" ]]; then
    echo "Missing $EMBEDDINGS_FILE. Copy the saved Assignment 5 NPZ from the original ICE run before submitting." >&2
    exit 2
fi

echo "========================================"
echo "AstroPT Assignment 6 Frozen-Embedding Probes"
echo "========================================"
echo "Date: $(date)"
echo "Hostname: $(hostname)"
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Embedding archive: $EMBEDDINGS_FILE"
python --version
python - <<'PY'
import sklearn
import numpy
print("scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)
PY

python scripts/validate_assignment6.py \
    --embeddings "$EMBEDDINGS_FILE" \
    --reference-results outputs/multitask_results.json \
    --output-dir outputs

echo "ASSIGNMENT 6 WORKFLOW COMPLETED SUCCESSFULLY"
echo "Finished: $(date)"
