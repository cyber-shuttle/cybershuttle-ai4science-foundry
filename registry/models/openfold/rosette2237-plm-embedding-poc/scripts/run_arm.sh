#!/bin/bash
#SBATCH -J plmpoc-arm
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00
#SBATCH --mem=48G
#SBATCH -t 01:15:00
#SBATCH --array=0-17
#SBATCH -o results/logs/%x-%A_%a.out
# GPU array job: one OpenFold arm per task (same seed, flags and template cutoff as the inference recipe).
# - Arms are defined in config/arms.tsv (task id -> arm name, model, target set, input directory).
#   Tasks 0-9: OpenFold MSA model (finetuning_no_templ_ptm_1) with subsampled MSAs, 109 chains.
#   Tasks 10-18: OpenFold SoloSeq (seq_model_esm1b_ptm) with PLM embeddings instead of an MSA.
#   Task 18 needs fit_mlp_adapter.sh first, so the default array stops at 17.
# - Output: $POC_RUNS/<arm>/{predictions/,timings.json}; the job fails if any prediction is missing.
# - 1 CPU: inference is GPU-bound, and ICE's GPU nodes often have a free GPU but only 1-2 free CPUs.
# - 75 min: arms take 10-25 min, but one took 55 min on a GPU that ran ~3x slower than the others.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc):
#     sbatch scripts/run_arm.sh                   # arms 0-17
#     sbatch --array=10,13 scripts/run_arm.sh     # a subset
#     TASK=10 bash scripts/run_arm.sh             # one arm in an interactive GPU session
set -eo pipefail
source scripts/config.sh
TASK=${SLURM_ARRAY_TASK_ID:-${TASK:-}}
[ -n "$TASK" ] || die "no task id: submit as an array job (sbatch --array=N) or set TASK=N"
ROW=$(awk -F'\t' -v t="$TASK" 'NR > 1 && $1 == t' config/arms.tsv)
[ -n "$ROW" ] || die "task $TASK is not in config/arms.tsv"
IFS=$'\t' read -r _ NAME MODEL TARGETS INPUTS _ <<< "$ROW"

case $MODEL in
    msa)     PRESET=model_3_ptm;         CKPT=$OF_PARAMS/openfold_params/finetuning_no_templ_ptm_1.pt ;;
    soloseq) PRESET=seq_model_esm1b_ptm; CKPT=$POC_WEIGHTS/openfold_soloseq_params/seq_model_esm1b_ptm.pt ;;
    *)       die "task $TASK ($NAME): model '$MODEL' is not run by this script" ;;
esac
require "$OF_REPO/run_pretrained_openfold.py" "$CKPT" "$POC_DATA/fasta/$TARGETS" "$POC_DATA/$INPUTS" \
        "$OF_DATA/mmcif" "$OF_DATA/mmcif_cache.json" "$OF_DATA/obsolete.dat"
N_EXPECTED=$(ls "$POC_DATA/fasta/$TARGETS" | wc -l)
N_INPUTS=$(ls "$POC_DATA/$INPUTS" | wc -l)
[ "$N_INPUTS" -eq "$N_EXPECTED" ] || die "$POC_DATA/$INPUTS has $N_INPUTS target directories, expected $N_EXPECTED"

activate_env
OUT=$POC_RUNS/$NAME
mkdir -p "$OUT"
echo "arm=$NAME targets=$TARGETS inputs=$INPUTS preset=$PRESET weights=--openfold_checkpoint_path $CKPT host=$(hostname)"
provenance
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

python "$OF_REPO/run_pretrained_openfold.py" "$POC_DATA/fasta/$TARGETS" "$OF_DATA/mmcif" \
    --use_precomputed_alignments "$POC_DATA/$INPUTS" \
    --output_dir "$OUT" \
    --config_preset "$PRESET" --openfold_checkpoint_path "$CKPT" \
    --model_device cuda:0 \
    --data_random_seed 42 \
    --skip_relaxation \
    --max_template_date "$MAX_TEMPLATE_DATE" \
    --release_dates_path "$OF_DATA/mmcif_cache.json" \
    --obsolete_pdbs_path "$OF_DATA/obsolete.dat"
N_DONE=$(ls "$OUT/predictions" | wc -l)
echo "predictions: $N_DONE"
[ "$N_DONE" -eq "$N_EXPECTED" ] || die "$NAME: $N_DONE predictions, expected $N_EXPECTED"
