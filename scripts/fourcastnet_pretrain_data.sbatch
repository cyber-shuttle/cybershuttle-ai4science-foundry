#!/bin/bash
#SBATCH --job-name=fcn-pt-data
#SBATCH --partition=coc-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=registry/models/fourcastnet/pretraining/%x-%A_%a.out
# As an array job, downloads one year per task (task id = year - 2000); without --array, computes normalization stats.
# Usage, from the repo root (env -u keeps the GPU settings from the config out of a CPU job):
#   JID=$(env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice --parsable --array=0-16,18 scripts/fourcastnet_pretrain_data.sbatch)
#   env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice --dependency=afterok:$JID scripts/fourcastnet_pretrain_data.sbatch
set -eo pipefail

source scripts/fourcastnet_research_config.env
module load $MODULES
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"
echo "date: $(date -Is)  host: $(hostname)  repo commit: $(git rev-parse HEAD)"

if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  python scripts/fourcastnet_pretrain_prefetch.py $((2000 + SLURM_ARRAY_TASK_ID))
else
  python scripts/fourcastnet_pretrain_stats.py
fi
