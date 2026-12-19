#!/usr/bin/env python
"""
Extract HyenaDNA (pretrained, no fine-tuning) sequence embeddings for a FASTA
file of real COI "DNA barcode" sequences across several species, as a proof
of concept for whether pretrained genomic-LM representations separate
species without any task-specific training.

Reuses the checkpoint-loading logic from
registry/models/biology/hyenadna/scripts/run_inference.py (same upstream
pinned commit), but instead of logits/log-likelihood, pools each sequence's
per-position hidden states into one fixed-length vector per sequence --
either by averaging over all positions (--pooling mean) or by taking only
the final position's hidden state (--pooling last), the natural "sequence
summary" position for a causal LM. --checkpoint also accepts any other
pretrained HyenaDNA checkpoint name (e.g. hyenadna-small-32k-seqlen) to test
whether a larger model changes the result.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import torch


def inject_substring(orig_str):
    modified = re.sub(r"\.mixer", ".mixer.layer", orig_str)
    modified = re.sub(r"\.mlp", ".mlp.layer", modified)
    return modified


def load_weights(scratch_dict, pretrained_dict, checkpointing=False):
    for key in scratch_dict:
        if "backbone" in key:
            key_loaded = "model." + key
            if checkpointing:
                key_loaded = inject_substring(key_loaded)
            if key_loaded not in pretrained_dict:
                raise KeyError(f"key mismatch loading pretrained weights: {key_loaded} not found")
            scratch_dict[key] = pretrained_dict[key_loaded]
    return scratch_dict


def load_pretrained_backbone(checkpoints_dir, model_name, device, HyenaDNAModel):
    model_dir = os.path.join(checkpoints_dir, model_name)
    if not os.path.isdir(model_dir):
        hf_url = f"https://huggingface.co/LongSafari/{model_name}"
        os.makedirs(checkpoints_dir, exist_ok=True)
        subprocess.run("git lfs install", shell=True, check=True)
        subprocess.run(f"cd {checkpoints_dir} && git clone {hf_url}", shell=True, check=True)

    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)

    scratch_model = HyenaDNAModel(**config, use_head=False, n_classes=2)
    loaded_ckpt = torch.load(
        os.path.join(model_dir, "weights.ckpt"), map_location=torch.device(device), weights_only=False
    )
    checkpointing = bool(config.get("checkpoint_mixer", False))
    state_dict = load_weights(scratch_model.state_dict(), loaded_ckpt["state_dict"], checkpointing=checkpointing)
    scratch_model.load_state_dict(state_dict)
    print(f"Loaded pretrained weights for {model_name} ok.")
    return scratch_model, config


def parse_fasta(path):
    records = []
    header, seq = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq)))
                header, seq = line[1:], []
            else:
                seq.append(line.strip())
    if header is not None:
        records.append((header, "".join(seq)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="hyenadna-tiny-1k-seqlen")
    parser.add_argument("--input_fasta", required=True)
    parser.add_argument("--vendor_dir", required=True)
    parser.add_argument("--checkpoints_dir", required=True)
    parser.add_argument("--output_npz", required=True)
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "last"])
    args = parser.parse_args()

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    sys.path.insert(0, args.vendor_dir)
    from standalone_hyenadna import CharacterTokenizer, HyenaDNAModel  # noqa: E402

    model, config = load_pretrained_backbone(args.checkpoints_dir, args.checkpoint, device, HyenaDNAModel)
    model.to(device)
    model.eval()

    layer_l_max = config.get("layer", {}).get("l_max")
    max_length = (layer_l_max - 2) if layer_l_max else 1024
    tokenizer = CharacterTokenizer(
        characters=["A", "C", "G", "T", "N"],
        model_max_length=max_length + 2,
        add_special_tokens=False,
        padding_side="left",
    )

    records = parse_fasta(args.input_fasta)
    print(f"Loaded {len(records)} sequences from {args.input_fasta}")

    labels, headers, mean_pooled, lengths = [], [], [], []
    with torch.inference_mode():
        for header, seq in records:
            seq = seq.upper()
            if len(seq) > max_length:
                print(f"SKIP (too long, {len(seq)} > {max_length}): {header}")
                continue
            species_label = header.split("|")[0]
            tok_ids = tokenizer(seq)["input_ids"]
            tok_tensor = torch.LongTensor(tok_ids).unsqueeze(0).to(device)
            hidden_states = model(tok_tensor)  # [1, seq_len, d_model]
            if torch.isnan(hidden_states).any():
                print(f"SKIP (NaN output): {header}")
                continue
            if args.pooling == "mean":
                pooled = hidden_states.mean(dim=1).squeeze(0).cpu().numpy()  # [d_model]
            else:
                pooled = hidden_states[:, -1, :].squeeze(0).cpu().numpy()  # [d_model]
            labels.append(species_label)
            headers.append(header)
            mean_pooled.append(pooled)
            lengths.append(len(seq))
            print(f"  {header}: len={len(seq)} -> pooled shape {pooled.shape}")

    X = np.stack(mean_pooled)
    np.savez(
        args.output_npz,
        X=X,
        labels=np.array(labels),
        headers=np.array(headers),
        lengths=np.array(lengths),
        d_model=config["d_model"],
        checkpoint=args.checkpoint,
        pooling=args.pooling,
    )
    print(f"\nSaved {X.shape[0]} embeddings (dim={X.shape[1]}) to {args.output_npz}")
    from collections import Counter
    print("Per-species counts:", dict(Counter(labels)))


if __name__ == "__main__":
    main()
