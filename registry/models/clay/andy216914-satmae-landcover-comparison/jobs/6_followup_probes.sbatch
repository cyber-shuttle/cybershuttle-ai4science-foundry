#!/bin/bash
#SBATCH --job-name=poc-followup-probes
#SBATCH --account=coc
#SBATCH --partition=coc-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
#
# Job 6 (CPU): the two follow-up experiments, with job 4's probe.
#   label_efficiency.py  Clay, SatMAE and spectral statistics trained on
#                        1-100% of the labels, 10 random draws per fraction
#   location_probe.py    Clay with zeros, real and shuffled locations, and
#                        what the location alone reveals
# Needs the features of jobs 3 and 5. The probes run in parallel, one per CPU.

set -euo pipefail
trap 'echo "== $SLURM_JOB_NAME FAILED at line $LINENO (exit $?)  $(date -Is)" >&2' ERR
: "${SLURM_SUBMIT_DIR:?Submit with sbatch from this folder (run_all.sh does).}"
cd "$SLURM_SUBMIT_DIR"
# shellcheck source=../config.sh
source config.sh
clay_make_dirs
echo "== $SLURM_JOB_NAME  job=$SLURM_JOB_ID  node=$(hostname)  start=$(date -Is)"
echo "== $(poc_code_version)"
clay_activate

echo "== Label efficiency"
python scripts/label_efficiency.py --data "$POC_DATA/packed" --emb "$POC_EMB" --results "$RESULTS"
echo "== Location"
python scripts/location_probe.py --data "$POC_DATA/packed" --emb "$POC_EMB" --results "$RESULTS"

echo "== Results"
cat "$RESULTS/label_efficiency.md"
echo
cat "$RESULTS/location.md"
echo "== FOLLOW-UP PROBES COMPLETED  end=$(date -Is)"
