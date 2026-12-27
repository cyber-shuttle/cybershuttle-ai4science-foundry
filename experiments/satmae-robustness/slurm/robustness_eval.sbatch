#!/bin/bash
#SBATCH --job-name=satmae-robustness
#SBATCH -A coc
#SBATCH -p coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/satmae_robustness_%j.out
#SBATCH --error=logs/satmae_robustness_%j.err

# Assignment 5: SatMAE spectral-band robustness experiment.
#
# Runs baseline + band-masking + band-noise conditions (see
# ../run_robustness_eval.py: default_conditions()) over the fMoW-Sentinel
# validation split, reusing the checkpoint and conda env from the verified
# Assignment 2 inference pipeline (registry/models/earth-science/satmae/).
#
# No usernames or user-specific absolute paths are hardcoded here. Every
# path is controlled by environment variables with defaults matching the
# existing satmae_* scripts' convention ($SATMAE_WORKDIR = ~/scratch/satmae).
# If your data/weights live elsewhere (e.g. a separate
# satmae-reproducible-inference checkout), export the *_OVERRIDE vars below
# before `sbatch`-ing this script, e.g.:
#
#   export SATMAE_DATA_ROOT=/path/to/satmae-reproducible-inference/data
#   export SATMAE_CSV=/path/to/satmae-reproducible-inference/data/val_prepared.csv
#   export SATMAE_CHECKPOINT=/path/to/satmae-reproducible-inference/weights/finetune-vit-base-e7.pth
#   export SATMAE_REPO=/path/to/satmae-reproducible-inference/third_party/SatMAE
#   sbatch experiments/satmae-robustness/slurm/robustness_eval.sbatch

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR}"
cd "${REPO_ROOT}"
mkdir -p logs experiments/satmae-robustness/results

SATMAE_WORKDIR="${SATMAE_WORKDIR:-$HOME/scratch/satmae}"
export SATMAE_REPO="${SATMAE_REPO:-$SATMAE_WORKDIR/SatMAE}"
DATA_ROOT="${SATMAE_DATA_ROOT:-$SATMAE_WORKDIR/data}"
CSV_PATH="${SATMAE_CSV:-$SATMAE_WORKDIR/data/val_prepared.csv}"
CHECKPOINT_PATH="${SATMAE_CHECKPOINT:-$SATMAE_WORKDIR/weights/finetune-vit-base-e7.pth}"
LIMIT="${SATMAE_ROBUSTNESS_LIMIT:-}"
OUT_DIR="${SATMAE_ROBUSTNESS_OUT_DIR:-experiments/satmae-robustness/results}"

echo "== job: satmae-robustness  job_id: ${SLURM_JOB_ID}  node: $(hostname) =="
date
echo "DATA_ROOT=${DATA_ROOT}"
echo "CSV_PATH=${CSV_PATH}"
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
echo "SATMAE_REPO=${SATMAE_REPO}"
echo "OUT_DIR=${OUT_DIR}"

echo "== nvidia-smi ==" | tee "logs/satmae_robustness_${SLURM_JOB_ID}_nvidia-smi.txt"
nvidia-smi | tee -a "logs/satmae_robustness_${SLURM_JOB_ID}_nvidia-smi.txt"

module load anaconda3 2>&1 || true
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u; conda activate "${SATMAE_CONDA_ENV:-$HOME/scratch/envs/satmae}"; set -u

echo "== torch/CUDA versions ==" | tee "logs/satmae_robustness_${SLURM_JOB_ID}_versions.txt"
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.version.cuda); print('cuda_available', torch.cuda.is_available())" \
  | tee -a "logs/satmae_robustness_${SLURM_JOB_ID}_versions.txt"

START_TIME=$(date +%s)

LIMIT_ARG=()
if [[ -n "${LIMIT}" ]]; then
  LIMIT_ARG=(--limit "${LIMIT}")
fi

python experiments/satmae-robustness/run_robustness_eval.py \
  --csv "${CSV_PATH}" \
  --data-root "${DATA_ROOT}" \
  --checkpoint "${CHECKPOINT_PATH}" \
  --batch-size 64 \
  --num-workers 8 \
  --seed 0 \
  --out-dir "${OUT_DIR}" \
  "${LIMIT_ARG[@]}"

END_TIME=$(date +%s)
echo "Wall time (s): $((END_TIME - START_TIME))" | tee "logs/satmae_robustness_${SLURM_JOB_ID}_walltime.txt"

echo "== sacct =="
sacct -j "${SLURM_JOB_ID}" --format=JobID,JobName,Partition,State,ExitCode,Elapsed,MaxRSS,MaxVMSize \
  | tee "logs/satmae_robustness_${SLURM_JOB_ID}_sacct.txt"

date
echo "== done =="
