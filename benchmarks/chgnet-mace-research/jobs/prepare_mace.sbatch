#!/usr/bin/env bash
#SBATCH --job-name=prepare-mace
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/prepare-mace-%j.out
#SBATCH --error=logs/prepare-mace-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
BASE_PYTHON="${1:?Pass the absolute path to the CHGNet environment Python}"
MACE_ENV="${2:?Pass a new absolute path for the MACE environment}"
WEIGHTS="${3:?Pass an absolute path for the MACE checkpoint}"
URL=https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model
EXPECTED_SHA256=01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845

if [[ ! -f "$WEIGHTS" ]]; then
  mkdir -p "$(dirname "$WEIGHTS")"
  curl --fail --location --retry 3 --connect-timeout 30 --max-time 240 \
    --output "$WEIGHTS.$SLURM_JOB_ID.partial" "$URL"
  printf '%s  %s\n' "$EXPECTED_SHA256" "$WEIGHTS.$SLURM_JOB_ID.partial" | sha256sum -c -
  mv -n "$WEIGHTS.$SLURM_JOB_ID.partial" "$WEIGHTS"
fi
printf '%s  %s\n' "$EXPECTED_SHA256" "$WEIGHTS" | sha256sum -c -

if [[ -e "$MACE_ENV" ]]; then
  echo "Choose a new environment path: $MACE_ENV" >&2
  exit 2
fi
"$BASE_PYTHON" -m venv --system-site-packages "$MACE_ENV"
"$MACE_ENV/bin/python" -m pip install --disable-pip-version-check -r requirements-mace.txt
"$MACE_ENV/bin/python" -m pip check
"$MACE_ENV/bin/python" -m pip freeze --local
"$MACE_ENV/bin/python" -c 'from mace.calculators import MACECalculator; import torch; assert torch.__version__.split("+")[0] == "2.5.1"'
