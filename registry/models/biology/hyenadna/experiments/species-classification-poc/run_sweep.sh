#!/bin/bash
# Assignment 6 extension: re-run the Assignment 5 pipeline across a small
# checkpoint x pooling-strategy sweep, to get genuinely new evidence on two
# of the "next steps" the Assignment 5 README flagged as unresolved:
#   - does a larger pretrained checkpoint (hyenadna-small-32k-seqlen,
#     256-dim/4-layer) change the mean-pooled result?
#   - does last-token pooling (vs. mean pooling) change the result?
# Run from this directory with VENDOR_DIR and CHECKPOINTS_DIR pointing at a
# checked-out vendor-hyena-dna repo (pinned commit d553021) and a directory
# HyenaDNA checkpoints get fetched into (see README "Environment & procedure").
set -euo pipefail

VENDOR_DIR="${VENDOR_DIR:?set VENDOR_DIR to your vendor-hyena-dna checkout}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:?set CHECKPOINTS_DIR to your checkpoints dir}"

declare -a COMBOS=(
  "hyenadna-tiny-1k-seqlen last"
  "hyenadna-small-32k-seqlen mean"
  "hyenadna-small-32k-seqlen last"
)

for tier in easy hard; do
  if [ "$tier" = "easy" ]; then fasta=data/coi_sequences.fasta; else fasta=data/coi_sequences_hard.fasta; fi
  for combo in "${COMBOS[@]}"; do
    read -r ckpt pooling <<< "$combo"
    tag="$(echo "$ckpt" | sed 's/hyenadna-//; s/-seqlen//; s/-/ /' | awk '{print $1}')_${pooling}_${tier}"
    echo "=== $tag ==="
    python extract_embeddings.py --checkpoint "$ckpt" --input_fasta "$fasta" \
      --vendor_dir "$VENDOR_DIR" --checkpoints_dir "$CHECKPOINTS_DIR" \
      --output_npz "outputs/embeddings_${tag}.npz" --device cpu --pooling "$pooling"
    python classify.py --embeddings_npz "outputs/embeddings_${tag}.npz" --fasta "$fasta" \
      --output_json "outputs/classification_results_${tag}.json" | tee "outputs/classify_${tag}_output.txt"
    python cluster_quality.py --embeddings_npz "outputs/embeddings_${tag}.npz" --fasta "$fasta" \
      --tier_name "$tag" | tee "outputs/cluster_quality_${tag}_output.txt"
  done
done
