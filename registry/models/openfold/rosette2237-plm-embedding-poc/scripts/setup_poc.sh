#!/bin/bash
#SBATCH -J plmpoc-setup
#SBATCH -p ice-cpu
#SBATCH -N 1 -n 1 -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o results/logs/%x-%j.out
# CPU job: PoC packages, ESM + SoloSeq weights, inputs (all under POC_ROOT).
# - Prerequisite: ../rosette2237-cameo-inference/scripts/setup.sh has completed (env, weights, CAMEO inputs).
# - Stages skip when their output exists; resubmit after a failure. Weights are always checked against
#   results/weights.sha256, so a corrupted or changed download stops the job.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/setup_poc.sh
set -eo pipefail
source scripts/config.sh
provenance
for f in "$OF_ENV/bin/python" "$OF_REPO/run_pretrained_openfold.py" "$OF_PARAMS/openfold_params/finetuning_no_templ_ptm_1.pt" \
         "$OF_DATA/alignments/7lew_B/pdb70_hits.hhr" "$OF_DATA/mmcif_cache.json" "$OF_DATA/duplicate_pdb_chains.txt" \
         "$RECIPE_DIR/results/data_manifest.tsv"; do
    [ -e "$f" ] || die "missing $f: run ../rosette2237-cameo-inference/scripts/setup.sh first"
done
activate_env
mkdir -p "$POC_PYLIB" "$POC_WEIGHTS/esm" "$POC_WEIGHTS/openfold_soloseq_params" "$POC_DATA" "$MPLCONFIGDIR"

# 1. Packages: hash-pinned wheels into POC_PYLIB; the recipe's conda env is not modified
python -c "import esm, matplotlib" 2>/dev/null || PIP_CACHE_DIR=$POC_ROOT/cache/pip \
    pip install -q --no-deps --require-hashes --only-binary=:all: --target "$POC_PYLIB" -r requirements-poc.txt
python -c "import esm, matplotlib; print('fair-esm', esm.__version__, '| matplotlib', matplotlib.__version__)"

# 2. Weights (~17 GB); sha256 written to results/weights.sha256 on first download, verified afterwards
fetch() { [ -s "$2" ] || { wget -q -T 60 -t 3 -O "$2.part" "$1" && mv "$2.part" "$2"; }; }
fetch https://openfold.s3.amazonaws.com/openfold_soloseq_params/seq_model_esm1b_ptm.pt \
    "$POC_WEIGHTS/openfold_soloseq_params/seq_model_esm1b_ptm.pt"
for m in esm1b_t33_650M_UR50S esm2_t12_35M_UR50D esm2_t30_150M_UR50D esm2_t33_650M_UR50D esm2_t36_3B_UR50D; do
    fetch "https://dl.fbaipublicfiles.com/fair-esm/models/$m.pt" "$POC_WEIGHTS/esm/$m.pt"
    fetch "https://dl.fbaipublicfiles.com/fair-esm/regression/$m-contact-regression.pt" "$POC_WEIGHTS/esm/$m-contact-regression.pt"
done
SUMS=$POC_DIR/results/weights.sha256
if [ -f "$SUMS" ]; then
    (cd "$POC_WEIGHTS" && sha256sum -c "$SUMS")
else
    (cd "$POC_WEIGHTS" && sha256sum openfold_soloseq_params/seq_model_esm1b_ptm.pt esm/*.pt) > "$SUMS"
fi

# 3. Inputs: FASTA for 181 chains, MSA depth series, template dirs, adapter training set (pinned), manifest
python scripts/prepare_inputs.py
du -sh "$POC_ROOT"/{pylib,weights,data}
