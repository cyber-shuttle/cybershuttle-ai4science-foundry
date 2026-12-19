#!/usr/bin/env python
"""
Species classification from HyenaDNA (pretrained, no fine-tuning) embeddings
vs. a trivial k-mer-composition baseline, evaluated with stratified 5-fold
cross-validation (60 sequences total is too small for a held-out test split
to be stable on its own).
"""
import argparse
from collections import Counter
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


def kmer_features(seqs, k=4):
    kmers = ["".join(p) for p in product("ACGT", repeat=k)]
    index = {kmer: i for i, kmer in enumerate(kmers)}
    X = np.zeros((len(seqs), len(kmers)), dtype=np.float32)
    for i, seq in enumerate(seqs):
        seq = seq.upper()
        n = 0
        for j in range(len(seq) - k + 1):
            sub = seq[j : j + k]
            if sub in index:
                X[i, index[sub]] += 1
                n += 1
        if n > 0:
            X[i] /= n  # normalize to frequency, so length doesn't leak the answer
    return X


def parse_fasta_seqs(path):
    headers, seqs = [], []
    header, seq = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    headers.append(header)
                    seqs.append("".join(seq))
                header, seq = line[1:], []
            else:
                seq.append(line.strip())
    if header is not None:
        headers.append(header)
        seqs.append("".join(seq))
    return headers, seqs


def evaluate(X, y, label, n_splits=5, seed=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    preds = cross_val_predict(clf, Xs, y, cv=skf)
    acc = accuracy_score(y, preds)
    print(f"\n=== {label} ===")
    print(f"5-fold CV accuracy: {acc:.4f}  ({int(round(acc * len(y)))}/{len(y)} correct)")
    print(classification_report(y, preds, zero_division=0))
    labels_sorted = sorted(set(y))
    cm = confusion_matrix(y, preds, labels=labels_sorted)
    print("Confusion matrix (rows=true, cols=pred):", labels_sorted)
    print(cm)
    return {"accuracy": float(acc), "labels": labels_sorted, "confusion_matrix": cm.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_npz", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    data = np.load(args.embeddings_npz, allow_pickle=True)
    X_hyenadna = data["X"]
    labels = data["labels"]
    headers = data["headers"]
    print(f"Loaded embeddings: X={X_hyenadna.shape}, species={sorted(Counter(labels).items())}")

    fasta_headers, fasta_seqs = parse_fasta_seqs(args.fasta)
    header_to_seq = dict(zip(fasta_headers, fasta_seqs))
    seqs_in_order = [header_to_seq[h] for h in headers]

    X_kmer = kmer_features(seqs_in_order, k=4)
    print(f"k-mer (k=4) baseline features: X={X_kmer.shape}")

    results = {}
    results["hyenadna_embeddings"] = evaluate(X_hyenadna, labels, "HyenaDNA mean-pooled embeddings (dim=128)")
    results["kmer_baseline"] = evaluate(X_kmer, labels, "4-mer frequency baseline (dim=256)")

    # random-label control: shuffle labels to sanity-check the pipeline isn't leaking info
    rng = np.random.default_rng(0)
    shuffled_labels = labels.copy()
    rng.shuffle(shuffled_labels)
    results["random_label_control"] = evaluate(
        X_hyenadna, shuffled_labels, "Control: HyenaDNA embeddings vs. SHUFFLED labels"
    )

    import json

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.output_json}")


if __name__ == "__main__":
    main()
