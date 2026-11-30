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
# - Tasks 0-9: OpenFold MSA model (finetuning_no_templ_ptm_1) with subsampled MSAs, 109 chains.
# - Tasks 10-18: OpenFold SoloSeq (seq_model_esm1b_ptm) with PLM embeddings instead of an MSA (18 needs fit_mlp_adapter.sh).
# - Output: $POC_RUNS/<arm>/{predictions/,timings.json}
# - 1 CPU: inference is GPU-bound, and ICE's GPU nodes often have a free GPU but only 1-2 free CPUs.
# - 75 min: arms take 10-25 min, but one took 55 min on a GPU that ran ~3x slower than the others.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc):
#     sbatch scripts/run_arm.sh               # all arms
#     sbatch --array=10,13 scripts/run_arm.sh # a subset
set -eo pipefail
source scripts/config.sh
activate_env

MSA="model_3_ptm --openfold_checkpoint_path $OF_PARAMS/openfold_params/finetuning_no_templ_ptm_1.pt"
SOLO="seq_model_esm1b_ptm --openfold_checkpoint_path $POC_WEIGHTS/openfold_soloseq_params/seq_model_esm1b_ptm.pt"
ARMS=(  # name  targets  inputs (under $POC_DATA)  preset + weights
    "msa_n1                   msa109 msa_depth/n1               $MSA"
    "msa_n2                   msa109 msa_depth/n2               $MSA"
    "msa_n4                   msa109 msa_depth/n4               $MSA"
    "msa_n8                   msa109 msa_depth/n8               $MSA"
    "msa_n16                  msa109 msa_depth/n16              $MSA"
    "msa_n32                  msa109 msa_depth/n32              $MSA"
    "msa_n64                  msa109 msa_depth/n64              $MSA"
    "msa_n128                 msa109 msa_depth/n128             $MSA"
    "msa_n256                 msa109 msa_depth/n256             $MSA"
    "msa_full_rewrite         msa109 msa_depth/full             $MSA"
    "soloseq_esm1b            all181 emb/esm1b                  $SOLO"
    "soloseq_esm1b_templates  msa109 emb/esm1b_templates        $SOLO"
    "soloseq_esm2_650m_raw    all181 emb/esm2_650m_raw          $SOLO"
    "soloseq_esm2_650m_adapter all181 emb/esm2_650m_adapter     $SOLO"
    "soloseq_esm2_3b_adapter  all181 emb/esm2_3b_adapter        $SOLO"
    "soloseq_esm2_150m_adapter all181 emb/esm2_150m_adapter     $SOLO"
    "soloseq_esm2_35m_adapter all181 emb/esm2_35m_adapter       $SOLO"
    "soloseq_zeros            all181 emb/zeros                  $SOLO"
    "soloseq_esm2_650m_mlp_adapter all181 emb/esm2_650m_mlp_adapter $SOLO"   # follow-up; needs fit_mlp_adapter.sh
)
read -r NAME TARGETS INPUTS PRESET WEIGHTS <<< "${ARMS[$SLURM_ARRAY_TASK_ID]}"
OUT=$POC_RUNS/$NAME
mkdir -p "$OUT"
echo "arm=$NAME targets=$TARGETS inputs=$INPUTS preset=$PRESET weights=$WEIGHTS host=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

python "$OF_REPO/run_pretrained_openfold.py" "$POC_DATA/fasta/$TARGETS" "$OF_DATA/mmcif" \
    --use_precomputed_alignments "$POC_DATA/$INPUTS" \
    --output_dir "$OUT" \
    --config_preset "$PRESET" $WEIGHTS \
    --model_device cuda:0 \
    --data_random_seed 42 \
    --skip_relaxation \
    --max_template_date "$MAX_TEMPLATE_DATE" \
    --release_dates_path "$OF_DATA/mmcif_cache.json" \
    --obsolete_pdbs_path "$OF_DATA/obsolete.dat"
echo "predictions: $(ls "$OUT/predictions" | wc -l)"
