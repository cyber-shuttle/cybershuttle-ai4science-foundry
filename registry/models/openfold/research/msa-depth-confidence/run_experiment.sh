#!/usr/bin/env bash
# Runs every target in targets.tsv under a list of MSA conditions, then scores
# all predictions against the RCSB structures in inputs/reference/.
#
#   example  6KWC_A only, with OpenFold's example MSA (the assignment 2 setup)
#   msa      every target with its full ColabFold MMseqs2 MSA (inputs/msa/)
#   single   every target with a query-only MSA (no evolutionary information)
#   d<N>     every target with its MSA cut to N sequences by subsample_msa.py
#
# Choose conditions with RESEARCH_CONDITIONS (default "example msa single").
# MSA_SAMPLE_SEED (default 0) sets the subsampling seed.
#
# Inference uses the validated OpenFold recipe from PR #46. Set
# OPENFOLD_RECIPE to that recipe folder (the one holding scripts/common.sh);
# its .env and conda env are used as they are.
# Writes results/run-<job id>/ in this folder.
set -euo pipefail

RESEARCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENFOLD_RECIPE="${OPENFOLD_RECIPE:-$RESEARCH_DIR/../../recipes/akshitk26-reproducible-inference}"
[[ -f "$OPENFOLD_RECIPE/scripts/common.sh" ]] \
  || { echo "error: set OPENFOLD_RECIPE to the PR #46 recipe folder (no scripts/common.sh in $OPENFOLD_RECIPE)" >&2; exit 1; }
source "$OPENFOLD_RECIPE/scripts/common.sh"

RUN_ID="${SLURM_JOB_ID:-interactive}"
RUN_DIR="$RESEARCH_DIR/results/run-$RUN_ID"
WORK="$OPENFOLD_WORK/research/run-$RUN_ID"
CONDITIONS="${RESEARCH_CONDITIONS:-example msa single}"
SEED="${MSA_SAMPLE_SEED:-0}"

if [[ -z "${CONDA_PREFIX:-}" || "$CONDA_PREFIX" != "$OPENFOLD_ENV" ]]; then
  load_modules
  activate_env
fi

ls "$RESEARCH_DIR"/inputs/fasta/*.fasta >/dev/null 2>&1 \
  || die "no inputs; run first on a login node: python fetch_inputs.py"

echo "== building alignment directories in $WORK"
rm -rf "$WORK"
depths=()
for cond in $CONDITIONS; do
  mkdir -p "$WORK/fasta/$cond" "$WORK/aln/$cond"
  [[ "$cond" =~ ^d([0-9]+)$ ]] && depths+=("${BASH_REMATCH[1]}")
done
if (( ${#depths[@]} )); then
  python "$RESEARCH_DIR/subsample_msa.py" "$WORK/sub" --depths "${depths[@]}" --seed "$SEED"
fi

for fasta in "$RESEARCH_DIR"/inputs/fasta/*.fasta; do
  id="$(basename "$fasta" .fasta)"
  seq="$(sed -n 2p "$fasta")"
  for cond in $CONDITIONS; do
    case "$cond" in
      example)
        [[ "$id" == 6KWC_A ]] || continue
        mkdir -p "$WORK/aln/example/$id"
        cp "$OPENFOLD_DIR/examples/monomer/alignments/6KWC_1/mgnify_hits.sto" \
           "$OPENFOLD_DIR/examples/monomer/alignments/6KWC_1/uniref90_hits.sto" "$WORK/aln/example/$id/"
        ;;
      msa)
        compgen -G "$RESEARCH_DIR/inputs/msa/$id/*.a3m.gz" >/dev/null || { echo "no msa for $id, skipping it in msa"; continue; }
        mkdir -p "$WORK/aln/msa/$id"
        for gz in "$RESEARCH_DIR"/inputs/msa/"$id"/*.a3m.gz; do
          gunzip -c "$gz" > "$WORK/aln/msa/$id/$(basename "$gz" .gz)"
        done
        ;;
      single)
        mkdir -p "$WORK/aln/single/$id"
        printf '>%s\n%s\n' "$id" "$seq" > "$WORK/aln/single/$id/query.a3m"
        ;;
      d[0-9]*)
        [[ -f "$WORK/sub/$cond/$id/subsampled.a3m" ]] || { echo "no msa for $id, skipping it in $cond"; continue; }
        cp -r "$WORK/sub/$cond/$id" "$WORK/aln/$cond/$id"
        ;;
      *) die "unknown condition: $cond" ;;
    esac
    cp "$fasta" "$WORK/fasta/$cond/"
  done
done

for cond in $CONDITIONS; do
  if ! compgen -G "$WORK/fasta/$cond/*.fasta" >/dev/null; then
    echo "== $cond: no targets, skipping"
    continue
  fi
  echo "== $cond: $(ls "$WORK/fasta/$cond" | sed 's/.fasta//' | tr '\n' ' ')"
  # run_inference.sh is the same command as the validated 6KWC run; only the
  # inputs, alignments and output folder change.
  FASTA_DIR="$WORK/fasta/$cond" ALIGNMENT_DIR="$WORK/aln/$cond" OUTPUT_DIR="$RUN_DIR/$cond" \
    bash "$OPENFOLD_RECIPE/scripts/run_inference.sh"
  rm -f "$RUN_DIR/$cond"/tmp_*.fasta
done

echo "== scoring"
python "$RESEARCH_DIR/summarize.py" "$RUN_DIR" --aln-root "$WORK/aln"
echo "research run finished: $RUN_DIR"
