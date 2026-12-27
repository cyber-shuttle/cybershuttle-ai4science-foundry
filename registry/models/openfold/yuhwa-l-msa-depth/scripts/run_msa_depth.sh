#!/bin/bash
# MSA-depth sweep: rerun OpenFold with only the first N sequences of each
# alignment file, everything else as in the baseline of the
# reproducible-inference recipe (same model, seed, templates, proteins).
#
# Run on a GPU node from this folder (registry/models/openfold/yuhwa-l-msa-depth):
#   ./scripts/run_msa_depth.sh 9OUF_A 6KWC_1 9Q5U_A 9NXH_A 9LB7_A
#
# Environment variables:
#   RECIPE_DIR  the reproducible-inference recipe (environment, alignments,
#               references, measure_inference.py). Default: ../yuhwa-l-reproducible-inference
#   DEPTHS      sequences to keep per alignment file. Default: "1 8 32 128"
#   RUN_NAME    output folder under runs/. Default: <gpu>-<Slurm job ID>, e.g. a100-7247623
# Results: runs/$RUN_NAME/depth-<N>/<protein>/ and runs/$RUN_NAME/depth-<N>/measurements.csv.
# Cut alignments are written to alignments/depth-<N>/ (not committed; regenerated each run).
set -eo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE_DIR="$(cd "${RECIPE_DIR:-$HERE/../yuhwa-l-reproducible-inference}" && pwd)"
if [[ ! -f "$RECIPE_DIR/scripts/measure_inference.py" || ! -f "$RECIPE_DIR/proteins.tsv" ]]; then
  echo "ERROR: RECIPE_DIR=$RECIPE_DIR is not the reproducible-inference recipe (see README step 1)." >&2
  exit 1
fi

export CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$HOME/scratch/.conda/envs}"
command -v conda >/dev/null 2>&1 || module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${OPENFOLD_ENV:-openfold-env}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/scratch/.triton-cache}"

DEPTHS="${DEPTHS:-1 8 32 128}"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -oiE 'a100|h100|h200|l40s|v100|rtx[^ ]*' | head -1 | tr 'A-Z' 'a-z' || true)
RUN_NAME="${RUN_NAME:-${gpu:-gpu}-${SLURM_JOB_ID:-local}}"
OUT="$HERE/runs/$RUN_NAME"

echo "Date: $(date -Is)  Job: ${SLURM_JOB_ID:-none}  Node: $(hostname)  Run: $RUN_NAME"
echo "Recipe: $RECIPE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

status=0
for target in "$@"; do
  # proteins.tsv columns: target residues released fasta alignments reference
  row=$(awk -F'\t' -v t="$target" '$1==t' "$RECIPE_DIR/proteins.tsv")
  if [[ -z $row ]]; then echo "ERROR: $target not in proteins.tsv" >&2; status=1; continue; fi
  IFS=$'\t' read -r _ _ released fasta alignments reference <<< "$row"
  for n in $DEPTHS; do
    python "$HERE/scripts/cut_msa.py" "$RECIPE_DIR/$alignments/$target" "$HERE/alignments/depth-$n/$target" "$n"
    # Templates must be older than the experimental structure: day before release.
    python "$RECIPE_DIR/scripts/measure_inference.py" --fasta "$RECIPE_DIR/$fasta" \
      --alignment-dir "$HERE/alignments/depth-$n" \
      --reference "$RECIPE_DIR/$reference" --reference-chain A \
      --max-template-date "$(date -d "$released -1 day" +%F)" \
      --warmup 0 --repeats 1 --output-dir "$OUT/depth-$n" \
      || { echo "FAILED: $target depth $n"; status=1; }
  done
done
exit $status
