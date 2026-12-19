#!/usr/bin/env python
"""Compare cluster separation quality (silhouette score) between HyenaDNA
embeddings and the k-mer baseline, since both saturate at 100% classification
accuracy and accuracy alone can't distinguish whether one feature space
separates species more cleanly than the other."""
import argparse
import json
from itertools import product

import numpy as np
from sklearn.metrics import silhouette_score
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
            X[i] /= n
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_npz", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--tier_name", required=True)
    args = parser.parse_args()

    data = np.load(args.embeddings_npz, allow_pickle=True)
    X_hyenadna = data["X"]
    labels = data["labels"]
    headers = data["headers"]

    fasta_headers, fasta_seqs = parse_fasta_seqs(args.fasta)
    header_to_seq = dict(zip(fasta_headers, fasta_seqs))
    seqs_in_order = [header_to_seq[h] for h in headers]
    X_kmer = kmer_features(seqs_in_order, k=4)

    scaler = StandardScaler()
    sil_hyenadna = silhouette_score(scaler.fit_transform(X_hyenadna), labels)
    sil_kmer = silhouette_score(scaler.fit_transform(X_kmer), labels)

    print(f"=== {args.tier_name} ===")
    print(f"Silhouette score (higher = cleaner species clusters, range [-1, 1]):")
    print(f"  HyenaDNA embeddings (dim={X_hyenadna.shape[1]}): {sil_hyenadna:.4f}")
    print(f"  4-mer baseline      (dim={X_kmer.shape[1]}): {sil_kmer:.4f}")
    return {"tier": args.tier_name, "silhouette_hyenadna": float(sil_hyenadna), "silhouette_kmer": float(sil_kmer)}


if __name__ == "__main__":
    main()
