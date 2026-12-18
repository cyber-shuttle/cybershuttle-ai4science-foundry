# ICE path defaults and conda load for this research recipe.
# Submit sbatch from this recipe directory.
#
# Do not `module load anaconda3` when conda is already on PATH. On a
# miniforge ICE account that clash, plus a conda-solved torch, fails
# at import (MKL iJIT_NotifyEvent).

export SATMAE_TEMPORAL_WORKDIR="${SATMAE_TEMPORAL_WORKDIR:-$HOME/scratch/satmae-temporal}"
export SATMAE_TEMPORAL_ENV="${SATMAE_TEMPORAL_ENV:-$HOME/scratch/envs/satmae-temporal}"
export SATMAE_CODE_DIR="${SATMAE_CODE_DIR:-$SATMAE_TEMPORAL_WORKDIR/SatMAE}"
export PRITHVI_ENV="${PRITHVI_ENV:-$HOME/scratch/envs/prithvi-eo}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$HOME/scratch/conda-pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/scratch/pip-cache}"
export TMPDIR="${TMPDIR:-$HOME/scratch/tmp}"

mkdir -p \
  "$SATMAE_TEMPORAL_WORKDIR"/{data,weights,results} \
  "$HOME/scratch/envs" \
  "$CONDA_PKGS_DIRS" \
  "$PIP_CACHE_DIR" \
  "$TMPDIR" \
  "$HF_HOME"

ice_load_conda() {
  if command -v conda >/dev/null 2>&1; then
    return 0
  fi
  module load miniforge/24.3.0-0 2>/dev/null \
    || module load miniforge 2>/dev/null \
    || module load anaconda3 2>/dev/null \
    || module load anaconda 2>/dev/null \
    || true
  command -v conda >/dev/null 2>&1
}

ice_source_conda() {
  if ! ice_load_conda; then
    echo "conda not found. On ICE: module load miniforge (or anaconda3)" >&2
    return 1
  fi
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  set -u
}

ice_activate_satmae() {
  ice_source_conda
  if [[ ! -x "${SATMAE_TEMPORAL_ENV}/bin/python" ]]; then
    echo "missing env $SATMAE_TEMPORAL_ENV — build it from the inference recipe (PR #38) first" >&2
    return 1
  fi
  set +u
  conda activate "$SATMAE_TEMPORAL_ENV"
  set -u
}
