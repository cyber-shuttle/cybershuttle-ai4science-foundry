#!/bin/bash
#SBATCH -J plmpoc-rngcheck
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o results/logs/%x-%j.out
# GPU job (reproducibility check): does a prediction depend on the other targets in the same OpenFold run?
# - OpenFold v2.2.0 samples MSA clusters and masks from the global torch RNG (seeded once per run) and processes
#   targets sorted by length, so each target's random draws depend on the targets before it.
# - Reruns 3 targets of the full-MSA control alone (same inputs, seed and flags) and compares them with the
#   109-target run in $POC_RUNS/msa_full_rewrite (scripts/compare_rng_order.py). Writes results/rng_order_check.json.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/check_rng_order.sh
set -eo pipefail
source scripts/config.sh
TAGS="7lew_B 7bcj_A 7dck_A"   # 7lew_B is processed first in both runs
CHECK=$POC_ROOT/checks/rng_order
require "$POC_RUNS/msa_full_rewrite/predictions" "$POC_DATA/msa_depth/full"
activate_env
provenance
rm -rf "$CHECK" && mkdir -p "$CHECK/fasta"
for t in $TAGS; do cp "$POC_DATA/fasta/msa109/$t.fasta" "$CHECK/fasta/"; done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python "$OF_REPO/run_pretrained_openfold.py" "$CHECK/fasta" "$OF_DATA/mmcif" \
    --use_precomputed_alignments "$POC_DATA/msa_depth/full" \
    --output_dir "$CHECK/out" \
    --config_preset model_3_ptm --openfold_checkpoint_path "$OF_PARAMS/openfold_params/finetuning_no_templ_ptm_1.pt" \
    --model_device cuda:0 --data_random_seed 42 --skip_relaxation \
    --max_template_date "$MAX_TEMPLATE_DATE" \
    --release_dates_path "$OF_DATA/mmcif_cache.json" --obsolete_pdbs_path "$OF_DATA/obsolete.dat"
python scripts/compare_rng_order.py "$CHECK/out" $TAGS
