#!/usr/bin/env bash
#SBATCH --job-name=mptrj-sample
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mptrj-sample-%j.out
#SBATCH --error=logs/mptrj-sample-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the research directory}"
python_bin="${1:?Pass the CHGNet Python executable}"
archive="${2:?Pass the Figshare v2 archive path}"
out="results/potential-comparison/data-${SLURM_JOB_ID}"
mkdir -p "$out"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

subset="$out/mptrj-200.json"
baseline="inputs/mptrj_subset.json"
sha256sum -c inputs/mptrj_subset.sha256
"$python_bin" scripts/capture_environment.py --out-dir "$out"
sha256sum scripts/{make_subset,capture_environment}.py jobs/sample_mptrj.sbatch \
  > "$out/source_checksums.sha256"
command=("$python_bin" scripts/make_subset.py --input "$archive" --output "$subset" \
  --count 200 --seed 42 --min-atoms 2 --max-atoms 64)
printf '%q ' "${command[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
"${command[@]}"
"$python_bin" - "$baseline" "$subset" <<'PY'
import json
import sys
from pathlib import Path

original, expanded = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
key = "source_file_sha256"
if original["provenance"][key] != expanded["provenance"][key]:
    raise ValueError("Archive SHA-256 differs from the original benchmark")
if expanded["records"][:24] != original["records"]:
    raise ValueError("The expanded sample does not preserve the original 24 frames")
if len({row["material_id"] for row in expanded["records"]}) != 200:
    raise ValueError("Expected exactly 200 distinct materials")
print("Verified archive hash and exact preservation of the first 24 records")
PY
sha256sum "$subset" > "$out/subset.sha256"
