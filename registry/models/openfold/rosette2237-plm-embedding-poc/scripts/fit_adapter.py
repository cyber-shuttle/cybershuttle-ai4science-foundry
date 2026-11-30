#!/usr/bin/env python
"""Ridge adapters from ESM-2 into ESM-1b embedding space, and the SoloSeq input directories.

- Fit: per-residue linear map with bias, ESM-2 (d) -> ESM-1b (1280), by ridge regression on the 2,000
  training chains. The penalty is chosen on an 80/20 chain split, then the map is refit on all chains.
- Fidelity vs the true ESM-1b embedding: R^2 = 1 - SSE/SST and mean per-residue cosine similarity, on
  the held-out training chains and on the 181 test chains (the test chains are never used for fitting).
- Writes $POC_DATA/emb/<arm>/<tag>/<tag>.pt in OpenFold's format ({"representations": {33: [L, 1280]}})
  for every SoloSeq arm, and results/adapter_metrics.json.
"""
import csv
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

POC_DATA = Path(os.environ["POC_DATA"])
RESULTS = Path(__file__).resolve().parents[1] / "results"
TARGET = "esm1b_t33_650M_UR50S"
SOURCES = {"esm2_35m": "esm2_t12_35M_UR50D", "esm2_150m": "esm2_t30_150M_UR50D",
           "esm2_650m": "esm2_t33_650M_UR50D", "esm2_3b": "esm2_t36_3B_UR50D"}
ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]  # penalty = alpha * mean diagonal of X^T X
SEED, DEV = 0, "cuda"


def load_train(name):
    d = torch.load(POC_DATA / "adapter" / f"{name}_train.pt")
    return d["labels"], d["offsets"], d["emb"]


def with_bias(x):
    return torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)], 1)


def gram(X, Y, chunk=65536):
    G = torch.zeros(X.shape[1] + 1, X.shape[1] + 1, dtype=torch.float64, device=DEV)
    C = torch.zeros(X.shape[1] + 1, Y.shape[1], dtype=torch.float64, device=DEV)
    for i in range(0, len(X), chunk):
        x = with_bias(X[i : i + chunk].to(DEV, torch.float64))
        G += x.T @ x
        C += x.T @ Y[i : i + chunk].to(DEV, torch.float64)
    return G, C


def solve(G, C, alpha):
    d = G.shape[0] - 1
    reg = torch.zeros_like(G)
    reg.diagonal()[:d] = alpha * torch.diagonal(G)[:d].mean()  # bias is not penalized
    return torch.linalg.solve(G + reg, C)


def apply(W, X):
    return (with_bias(X.to(DEV, torch.float64)) @ W).float()


def fidelity(Yhat, Y):
    Y, Yhat = Y.to(DEV, torch.float32), Yhat.to(DEV, torch.float32)
    sse, sst = ((Yhat - Y) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    return {"r2": float(1 - sse / sst), "mean_cosine": float(F.cosine_similarity(Yhat, Y, dim=1).mean())}


def save_arm(arm, tag, e):
    path = POC_DATA / "emb" / arm / tag / f"{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"label": tag, "representations": {33: e.float().clone()}}, path)


def main():
    groups = {r["tag"]: r["group"] for r in csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t")}
    tags = sorted(groups)
    raw = lambda name: {t: torch.load(POC_DATA / "emb_raw" / name / f"{t}.pt") for t in tags}
    y_test = raw(TARGET)
    Yt = torch.cat([y_test[t] for t in tags])

    for t in tags:  # ESM-1b as SoloSeq was trained, with/without templates, and the no-information control
        save_arm("esm1b", t, y_test[t])
        save_arm("zeros", t, torch.zeros_like(y_test[t]))
        if groups[t] == "msa109":
            save_arm("esm1b_templates", t, y_test[t])

    labels, offsets, Y = load_train(TARGET)
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(SEED))
    val = torch.zeros(len(Y), dtype=torch.bool)
    for i in order[: len(labels) // 5].tolist():
        val[offsets[i] : offsets[i + 1]] = True

    metrics = {}
    for short, name in SOURCES.items():
        l2, o2, X = load_train(name)
        assert l2 == labels and torch.equal(o2, offsets), name
        G, C = gram(X[~val], Y[~val])
        scan = {str(a): fidelity(apply(solve(G, C, a), X[val]), Y[val]) for a in ALPHAS}
        alpha = max(ALPHAS, key=lambda a: scan[str(a)]["r2"])
        W = solve(*gram(X, Y), alpha)  # refit on all training chains
        x_test = raw(name)
        Xt = torch.cat([x_test[t] for t in tags])
        adapted = apply(W, Xt).cpu()
        m = {"source": name, "dim_in": X.shape[1], "n_train_chains": len(labels), "n_train_residues": len(X),
             "n_val_residues": int(val.sum()), "alpha_scan_val": scan, "alpha": alpha,
             "val": scan[str(alpha)], "test_181": fidelity(adapted, Yt)}
        if X.shape[1] == Yt.shape[1]:  # same width as ESM-1b: what a zero-shot swap would feed SoloSeq
            m["test_181_without_adapter"] = fidelity(Xt, Yt)
        metrics[short] = m
        print(short, json.dumps({k: v for k, v in m.items() if k != "alpha_scan_val"}), flush=True)

        start = 0
        for t in tags:
            n = len(x_test[t])
            save_arm(f"{short}_adapter", t, adapted[start : start + n])
            if short == "esm2_650m":
                save_arm("esm2_650m_raw", t, x_test[t])
            start += n
        torch.save({"W": W.cpu(), "alpha": alpha, "source": name, "target": TARGET}, POC_DATA / "adapter" / f"{short}_ridge.pt")
    (RESULTS / "adapter_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
