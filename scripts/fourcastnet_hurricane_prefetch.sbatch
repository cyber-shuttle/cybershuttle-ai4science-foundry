#!/bin/bash
#SBATCH --job-name=fcn-hurricane-data
#SBATCH --partition=coc-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=registry/models/fourcastnet/hurricane/%x-%j.out
# Downloads IBTrACS, the land-sea mask and 0.25° ERA5 for the hurricane start dates (CPU node).
# Usage, from the repo root (env -u keeps the GPU settings from the config out of a CPU job):
#   env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice scripts/fourcastnet_hurricane_prefetch.sbatch
set -eo pipefail

source scripts/fourcastnet_research_config.env
module load $MODULES
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"
echo "date: $(date -Is)  host: $(hostname)  repo commit: $(git rev-parse HEAD)"

python -u scripts/fourcastnet_hurricane_prefetch.py
