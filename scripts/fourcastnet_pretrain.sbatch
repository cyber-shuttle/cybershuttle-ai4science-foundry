#!/bin/bash
#SBATCH --job-name=fcn-pt
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=registry/models/fourcastnet/pretraining/%x-%j.out
# Train from scratch on N years of 1.5° ERA5. Partition, account, QOS and GPU come from the config.
# Usage, from the repo root:  source scripts/fourcastnet_research_config.env && sbatch scripts/fourcastnet_pretrain.sbatch YEARS [STEPS]
set -eo pipefail

source scripts/fourcastnet_research_config.env
module load $MODULES
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"

YEARS=$1
STEPS=${2:-$PRETRAIN_STEPS}
RUN_DIR="$PRETRAIN_DIR/runs/${YEARS}y-$SLURM_JOB_ID"

echo "date: $(date -Is)  host: $(hostname)  job: $SLURM_JOB_ID  years: $YEARS  steps: $STEPS"
echo "repo commit: $(git rev-parse HEAD)"
echo "FourCastNet commit: $(git -C "$FCN_REPO_DIR" rev-parse HEAD)"
python -c "import sys, torch, numpy; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python -u scripts/fourcastnet_pretrain.py --years "$YEARS" --steps "$STEPS" --out "$RUN_DIR"

mkdir -p "$PRETRAIN_EVIDENCE_DIR/runs/$(basename $RUN_DIR)"
cp "$RUN_DIR"/{config.json,log.csv} "$PRETRAIN_EVIDENCE_DIR/runs/$(basename $RUN_DIR)/"
