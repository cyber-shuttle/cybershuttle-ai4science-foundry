#!/usr/bin/env bash
#SBATCH --job-name=mlip-analysis
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/mlip-analysis-%j.out
#SBATCH --error=logs/mlip-analysis-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the research directory}"
python_bin="${1:?Pass the CHGNet Python executable}"
data="results/potential-comparison/data-${2:?Pass the dataset job ID}"
core="results/potential-comparison/core-${3:?Pass the silicon and timing job ID}"
expanded="results/potential-comparison/expanded-${4:?Pass the 200-material inference job ID}"
out="results/potential-comparison/analysis-${SLURM_JOB_ID}"
mkdir -p "$out"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="$out/matplotlib-cache"

for manifest in "$data/subset.sha256" "$core/artifact_checksums.sha256" \
    "$expanded/artifact_checksums.sha256" inputs/mptrj_subset.sha256; do
  sha256sum -c "$manifest"
done
"$python_bin" scripts/capture_environment.py --out-dir "$out"
"$python_bin" -m pytest -q tests | tee "$out/pytest.txt"
"$python_bin" scripts/potential_comparison_analysis.py --core "$core" --expanded "$expanded" \
  --subset "$data/mptrj-200.json" --original-subset inputs/mptrj_subset.json \
  --assignment5 results/assignment-5/unified-7389684 --output "$out"
