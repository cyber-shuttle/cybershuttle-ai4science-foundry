#!/bin/bash
#SBATCH --job-name=fcn-pt-eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=registry/models/fourcastnet/pretraining/%x-%j.out
# Score trained runs on the test year.
# Usage, from the repo root:  source scripts/fourcastnet_research_config.env && sbatch scripts/fourcastnet_pretrain_eval.sbatch RUN_DIR...
set -eo pipefail

source scripts/fourcastnet_research_config.env
module load $MODULES
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"
echo "date: $(date -Is)  host: $(hostname)  job: $SLURM_JOB_ID  repo commit: $(git rev-parse HEAD)"

python -u scripts/fourcastnet_pretrain_eval.py "$@" --out "$PRETRAIN_EVIDENCE_DIR/eval-$SLURM_JOB_ID"
