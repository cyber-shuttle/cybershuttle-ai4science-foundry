#!/usr/bin/env bash
#SBATCH --job-name=mlip-compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/mlip-compare-%j.out
#SBATCH --error=logs/mlip-compare-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the research directory}"
mode="${1:?Pass core or expanded}"
chgnet_python="${2:?Pass the CHGNet Python executable}"
mace_python="${3:?Pass the MACE Python executable}"
weights="${4:?Pass the MACE-MP-0 medium checkpoint}"
out="results/potential-comparison/$mode-${SLURM_JOB_ID}"
mkdir -p "$out"/{chgnet,mace,inputs}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

run() {
  printf '%q ' "$@" >> "$out/commands.txt"
  printf '\n' >> "$out/commands.txt"
  "$@"
}

predict() {
  local model="$1" task="$2" input="$3" output="$4"
  if [[ "$model" == mace ]]; then
    run srun "$mace_python" scripts/unified_inference.py mace "$task" \
      --input "$input" --output "$output" --checkpoint "$weights"
  else
    run srun "$chgnet_python" scripts/unified_inference.py chgnet "$task" \
      --input "$input" --output "$output"
  fi
}

sha256sum scripts/{potential_comparison_inputs,unified_inputs,unified_inference,make_subset,capture_environment}.py \
  jobs/compare_potentials.sbatch > "$out/source_checksums.sha256"
printf '%s  %s\n' 01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845 "$weights" \
  | sha256sum -c -
chgnet_weights=$("$chgnet_python" -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("chgnet").origin).parent / "pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar")')
printf '%s  %s\n' d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1 "$chgnet_weights" \
  | sha256sum -c -
run "$chgnet_python" scripts/capture_environment.py --out-dir "$out/chgnet"
run "$mace_python" scripts/capture_environment.py --out-dir "$out/mace"

case "$mode" in
  core)
    baseline=inputs/mptrj_subset.json
    pristine=results/assignment-5/unified-7389684/inputs/perturbation.json
    sha256sum -c inputs/mptrj_subset.sha256
    run "$chgnet_python" scripts/potential_comparison_inputs.py bond-sweep --source "$pristine" \
      --output "$out/inputs/bond_sweep.json"
    run "$chgnet_python" scripts/potential_comparison_inputs.py benchmark --source "$baseline" \
      --output "$out/inputs/benchmark.json"
    for model in chgnet mace; do
      predict "$model" bond-sweep "$out/inputs/bond_sweep.json" "$out/$model/bond_sweep.json"
    done
    printf 'trial,first,second\n' > "$out/trial_order.csv"
    for trial in 1 2 3 4 5 6; do
      order=(mace chgnet)
      if (( trial % 2 == 0 )); then
        order=(chgnet mace)
      fi
      printf '%s,%s,%s\n' "$trial" "${order[@]}" >> "$out/trial_order.csv"
      for model in "${order[@]}"; do
        predict "$model" benchmark "$out/inputs/benchmark.json" "$out/$model/trial-$trial.json"
      done
    done
    ;;
  expanded)
    subset="${5:?Pass the 200-material subset path}"
    sha256sum -c "$(dirname "$subset")/subset.sha256"
    run "$chgnet_python" scripts/potential_comparison_inputs.py benchmark --source "$subset" \
      --output "$out/inputs/expanded.json"
    for model in chgnet mace; do
      predict "$model" disagreement "$out/inputs/expanded.json" "$out/$model/expanded.json"
    done
    ;;
  *)
    echo "Unknown experiment group: $mode" >&2
    exit 2
    ;;
esac
find "$out" -type f ! -name artifact_checksums.sha256 -print0 \
  | sort -z | xargs -0 sha256sum > "$out/artifact_checksums.sha256"
