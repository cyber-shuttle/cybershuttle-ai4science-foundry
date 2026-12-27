#!/usr/bin/env bash
# MSA depth job: every target with its MSA cut to 1, 16, 128 and 1024 sequences.
# Submit from this research folder, with OPENFOLD_RECIPE pointing at the
# PR #46 recipe folder (the one holding scripts/common.sh):
#   export OPENFOLD_RECIPE=~/scratch/cybershuttle-ai4science-foundry/registry/models/biology/openfold/recipes/akshitk26-reproducible-inference
#   sbatch jobs/depth.sbatch
# Inputs are committed; fetch_inputs.py is only needed for new targets.
#SBATCH --job-name=openfold-depth
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=rtx_6000:1
#SBATCH --time=01:30:00
#SBATCH --output=evidence/slurm-%j.out
#SBATCH --error=evidence/slurm-%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
[[ -f run_experiment.sh ]] || { echo "submit this job from the research folder" >&2; exit 1; }
[[ -f "${OPENFOLD_RECIPE:-}/scripts/common.sh" ]] \
  || { echo "export OPENFOLD_RECIPE=<PR #46 recipe folder> before sbatch" >&2; exit 1; }
export RESEARCH_CONDITIONS="${RESEARCH_CONDITIONS:-d1 d16 d128 d1024}"
source "$OPENFOLD_RECIPE/scripts/common.sh"
command -v nvidia-smi >/dev/null 2>&1 \
  || die "no NVIDIA GPU on $(hostname); request an NVIDIA type such as --gpus=rtx_6000:1"
load_modules
activate_env

{
  date
  hostname
  echo "conditions: $RESEARCH_CONDITIONS  seed: ${MSA_SAMPLE_SEED:-0}"
  git -C "$SLURM_SUBMIT_DIR" rev-parse HEAD || true
  module list
  nvidia-smi
} > "evidence/platform-${SLURM_JOB_ID}.txt" 2>&1

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total \
  --format=csv,noheader,nounits --loop=1 \
  > "evidence/gpu-memory-${SLURM_JOB_ID}.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

bash "$OPENFOLD_RECIPE/scripts/setup_check.sh"
/usr/bin/time -v bash run_experiment.sh
date
