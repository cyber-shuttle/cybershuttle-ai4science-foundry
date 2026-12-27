#!/usr/bin/env bash
#SBATCH --job-name=unified-mlip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/unified-%j.out
#SBATCH --error=logs/unified-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
CHGNET_PYTHON="${1:?Pass the path to the CHGNet environment Python}"
MACE_PYTHON="${2:?Pass the path to the MACE environment Python}"
WEIGHTS="${3:?Pass the path to the MACE checkpoint}"
OUT="results/unified-${SLURM_JOB_ID}"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1

sha256sum -c inputs/mptrj_subset.sha256
sha256sum scripts/{unified_inputs,unified_inference,metrics,make_subset,capture_environment}.py \
  jobs/unified_gpu.sbatch > "$OUT/source_checksums.sha256"
"$CHGNET_PYTHON" scripts/capture_environment.py --out-dir "$OUT/chgnet"
"$MACE_PYTHON" scripts/capture_environment.py --out-dir "$OUT/mace"
"$CHGNET_PYTHON" scripts/unified_inputs.py --subset inputs/mptrj_subset.json \
  --smoke results/slurm-6150476/smoke_predictions.json --out-dir "$OUT/inputs"

status=0
for mode in smoke benchmark perturbation; do
  srun "$CHGNET_PYTHON" scripts/unified_inference.py chgnet "$mode" \
    --input "$OUT/inputs/$mode.json" --output "$OUT/chgnet/$mode.json" || status=1
  srun "$MACE_PYTHON" scripts/unified_inference.py mace "$mode" --checkpoint "$WEIGHTS" \
    --input "$OUT/inputs/$mode.json" --output "$OUT/mace/$mode.json" || status=1
  if [[ "$mode" == smoke && "$status" -ne 0 ]]; then
    exit "$status"
  fi
done
exit "$status"
