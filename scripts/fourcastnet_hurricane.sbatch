#!/bin/bash
#SBATCH --job-name=fcn-hurricane
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=registry/models/fourcastnet/hurricane/%x-%j.out
# 5-day forecasts from the hurricane start dates with the v0 weights (NVlabs inference) and the pretrained runs, then tracking.
# Usage, from the repo root, after fourcastnet_hurricane_prefetch.py:
#   source scripts/fourcastnet_research_config.env && sbatch scripts/fourcastnet_hurricane.sbatch [PRETRAIN_RUN_DIR...]
set -eo pipefail

source scripts/fourcastnet_research_config.env
module load $MODULES
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"

export INIT_TIMES="$HURRICANE_INITS" DATA_DIR="$HURRICANE_DIR/data"
RUN_DIR="$HURRICANE_DIR/runs/$SLURM_JOB_ID"
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=("$PRETRAIN_DIR"/runs/*y-*)

echo "date: $(date -Is)  host: $(hostname)  job: $SLURM_JOB_ID  init times: $INIT_TIMES"
echo "repo commit: $(git rev-parse HEAD)"
echo "FourCastNet commit: $(git -C "$FCN_REPO_DIR" rev-parse HEAD)"
python -c "import sys, torch, numpy; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

SECONDS=0
python scripts/fourcastnet_inference.py --out "$RUN_DIR"
echo "v0 forecast time: ${SECONDS}s"

python -u scripts/fourcastnet_hurricane.py "$RUN_DIR" "${RUNS[@]}" --out "$HURRICANE_EVIDENCE_DIR/$SLURM_JOB_ID"
