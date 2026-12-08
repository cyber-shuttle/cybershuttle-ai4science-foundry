"""Phase 2 experiment: does the DNABERT-2-bridged representation carry
task-relevant signal, compared to HyenaDNA's own native embedding?

Reuses the model-loading and bridging code from dnabert2_hyenadna_bridge.py
unchanged. For a sample of the cached GenomicBenchmarks
`dummy_mouse_enhancers_ensembl` enhancer-classification task (the same
dataset used for the Assignment 2 from-scratch training baseline,
val/accuracy 0.711), this computes two mean-pooled sequence embeddings per
example -- HyenaDNA's native embedding, and the DNABERT-2-bridged embedding
-- and fits a simple logistic-regression probe on each. Neither model's own
weights are trained here; only the probe's linear head is. This is a
cheaper, faster signal than full fine-tuning, and it isolates the question
this assignment's research is actually about: does the bridged
representation preserve task-relevant structure, not whether a bigger
classifier could do better.

Usage:
    python probe_genomic_benchmark.py --data-dir /path/to/dummy_mouse_enhancers_ensembl \
        --train-per-class 150 --test-per-class 75
"""

import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dnabert2_hyenadna_bridge import (  # noqa: E402
    HYENADNA_MODEL, MAX_LENGTH, CrossModelBridge, load_dnabert2, load_hyenadna,
)

sys.path.insert(0, os.environ.get("HYENADNA_REPO", os.path.expanduser("~/scratch/hyena-dna")))
from standalone_hyenadna import CharacterTokenizer  # noqa: E402


def load_split(data_dir, split, per_class, seed=0):
    import random
    rng = random.Random(seed)
    examples = []
    for label, cls in enumerate(["negative", "positive"]):
        paths = sorted(glob.glob(os.path.join(data_dir, split, cls, "*.txt")))
        rng.shuffle(paths)
        for path in paths[:per_class]:
            with open(path) as f:
                seq = f.read().strip().upper().replace("N", "A")
            examples.append((seq[:MAX_LENGTH], label))
    rng.shuffle(examples)
    return examples


def embed_native(seq, model, tokenizer, device):
    tok = torch.LongTensor(tokenizer(seq)["input_ids"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        out = model(tok)  # [1, L, d_model]
    return out.mean(dim=1).squeeze(0).cpu().numpy()


def embed_bridged(seq, bridge, dnabert2_model, dnabert2_tokenizer, hyenadna_tokenizer, device):
    ids = dnabert2_tokenizer(seq, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        hidden = dnabert2_model(ids)[0]
    target_len = len(hyenadna_tokenizer(seq)["input_ids"])
    with torch.no_grad():
        out = bridge(hidden, target_len)
    return out.mean(dim=1).squeeze(0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True,
                         help="path to .../dummy_mouse_enhancers_ensembl")
    parser.add_argument("--checkpoint-dir", default=os.path.expanduser("~/scratch/hyena-dna/checkpoints"))
    parser.add_argument("--train-per-class", type=int, default=150)
    parser.add_argument("--test-per-class", type=int, default=75)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    train_examples = load_split(args.data_dir, "train", args.train_per_class)
    test_examples = load_split(args.data_dir, "test", args.test_per_class)
    print(f"train: {len(train_examples)} examples, test: {len(test_examples)} examples", flush=True)

    print("loading HyenaDNA...", flush=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    hyenadna_model, hyenadna_config = load_hyenadna(args.checkpoint_dir, HYENADNA_MODEL, device)
    hyenadna_model.to(device)
    hyenadna_model.eval()
    d_model = hyenadna_config["d_model"]
    hyenadna_tokenizer = CharacterTokenizer(characters=["A", "C", "G", "T", "N"], model_max_length=MAX_LENGTH)

    print("loading DNABERT-2...", flush=True)
    dnabert2_model, dnabert2_tokenizer = load_dnabert2(device)
    bridge = CrossModelBridge(hyenadna_model.backbone, d_model).to(device)

    def embed_all(examples, tag):
        native_feats, bridged_feats, labels = [], [], []
        for i, (seq, label) in enumerate(examples):
            native_feats.append(embed_native(seq, hyenadna_model, hyenadna_tokenizer, device))
            bridged_feats.append(embed_bridged(
                seq, bridge, dnabert2_model, dnabert2_tokenizer, hyenadna_tokenizer, device))
            labels.append(label)
            if (i + 1) % 50 == 0:
                print(f"[{tag}] embedded {i + 1}/{len(examples)}", flush=True)
        return native_feats, bridged_feats, labels

    print("embedding train split...", flush=True)
    train_native, train_bridged, train_labels = embed_all(train_examples, "train")
    print("embedding test split...", flush=True)
    test_native, test_bridged, test_labels = embed_all(test_examples, "test")

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def probe_accuracy(train_x, train_y, test_x, test_y, tag):
        scaler = StandardScaler().fit(train_x)
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(train_x), train_y)
        acc = clf.score(scaler.transform(test_x), test_y)
        print(f"[probe:{tag}] test accuracy: {acc:.3f}", flush=True)
        return acc

    native_acc = probe_accuracy(train_native, train_labels, test_native, test_labels, "hyenadna-native")
    bridged_acc = probe_accuracy(train_bridged, train_labels, test_bridged, test_labels, "dnabert2-bridged")

    print(f"\n=== SUMMARY ===", flush=True)
    print(f"HyenaDNA-native embedding + linear probe:  {native_acc:.3f}", flush=True)
    print(f"DNABERT-2-bridged embedding + linear probe: {bridged_acc:.3f}", flush=True)
    print(f"Assignment 2 from-scratch trained baseline: 0.711", flush=True)
    print("PROBE RUN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
