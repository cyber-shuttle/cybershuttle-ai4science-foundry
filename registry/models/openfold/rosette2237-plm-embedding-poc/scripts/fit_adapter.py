#!/usr/bin/env python
"""Ridge adapters from ESM-2 into ESM-1b embedding space, and the SoloSeq input directories.

- Fit: per-residue linear map with bias, ESM-2 (d) -> ESM-1b (1280), by ridge regression on the 2,000
  training chains. The penalty is chosen on an 80/20 chain split, then the map is refit on all chains.
- Fidelity vs the true ESM-1b embedding: R^2 = 1 - SSE/SST and mean per-residue cosine similarity, on
  the held-out training chains and on the 181 test chains (the test chains are never used for fitting).
- Writes $POC_DATA/emb/<arm>/<tag>/<tag>.pt in OpenFold's format ({"representations": {33: [L, 1280]}})
  for every SoloSeq arm except the MLP follow-up, $POC_DATA/adapter/<esm2>_ridge.pt and adapter_metrics.json.

Usage (GPU; after 'source scripts/config.sh && activate_env'): python scripts/fit_adapter.py
"""
import json

import torch

from poc_adapters import (fidelity, load, load_train, normal_equations, ridge_apply, ridge_solve,
                          save_soloseq_embedding, embedding_path, validation_mask)
from poc_common import env_path, load_manifest, results_dir, write_json

TARGET = "esm1b_t33_650M_UR50S"
SOURCES = {"esm2_35m": "esm2_t12_35M_UR50D", "esm2_150m": "esm2_t30_150M_UR50D",
           "esm2_650m": "esm2_t33_650M_UR50D", "esm2_3b": "esm2_t36_3B_UR50D"}
ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]  # penalty = alpha * mean diagonal of X^T X
DEV = "cuda"


def fid(Yhat, Y):  # fidelity in float32 on the GPU
    return fidelity(Yhat.to(DEV, torch.float32), Y.to(DEV, torch.float32))


def main():
    if not torch.cuda.is_available():
        raise SystemExit("fit_adapter.py needs a CUDA GPU (submit scripts/embed_and_fit.sh)")
    data, results = env_path("POC_DATA"), results_dir()
    groups = {r["tag"]: r["group"] for r in load_manifest(results)}
    tags = sorted(groups)
    raw = lambda name: {t: load(data / "emb_raw" / name / f"{t}.pt") for t in tags}
    y_test = raw(TARGET)
    Yt = torch.cat([y_test[t] for t in tags])

    for t in tags:  # ESM-1b as SoloSeq was trained, with/without templates, and the no-information control
        save_soloseq_embedding(embedding_path(data, "esm1b", t), t, y_test[t])
        save_soloseq_embedding(embedding_path(data, "zeros", t), t, torch.zeros_like(y_test[t]))
        if groups[t] == "msa109":
            save_soloseq_embedding(embedding_path(data, "esm1b_templates", t), t, y_test[t])

    labels, offsets, Y = load_train(data, TARGET)
    val = validation_mask(offsets)

    metrics = {}
    for short, name in SOURCES.items():
        l2, o2, X = load_train(data, name)
        if l2 != labels or not torch.equal(o2, offsets):
            raise SystemExit(f"{name}: training chains differ from {TARGET}'s; rerun embed.py")
        G, C = normal_equations(X[~val], Y[~val], DEV)
        scan = {str(a): fid(ridge_apply(ridge_solve(G, C, a), X[val]), Y[val]) for a in ALPHAS}
        alpha = max(ALPHAS, key=lambda a: scan[str(a)]["r2"])
        W = ridge_solve(*normal_equations(X, Y, DEV), alpha)  # refit on all training chains
        x_test = raw(name)
        Xt = torch.cat([x_test[t] for t in tags])
        adapted = ridge_apply(W, Xt).cpu()
        m = {"source": name, "dim_in": X.shape[1], "n_train_chains": len(labels), "n_train_residues": len(X),
             "n_val_residues": int(val.sum()), "alpha_scan_val": scan, "alpha": alpha,
             "val": scan[str(alpha)], "test_181": fid(adapted, Yt)}
        if X.shape[1] == Yt.shape[1]:  # same width as ESM-1b: what a zero-shot swap would feed SoloSeq
            m["test_181_without_adapter"] = fid(Xt, Yt)
        metrics[short] = m
        print(short, json.dumps({k: v for k, v in m.items() if k != "alpha_scan_val"}), flush=True)

        start = 0
        for t in tags:
            n = len(x_test[t])
            save_soloseq_embedding(embedding_path(data, f"{short}_adapter", t), t, adapted[start : start + n])
            if short == "esm2_650m":
                save_soloseq_embedding(embedding_path(data, "esm2_650m_raw", t), t, x_test[t])
            start += n
        torch.save({"W": W.cpu(), "alpha": alpha, "source": name, "target": TARGET}, data / "adapter" / f"{short}_ridge.pt")
    write_json(results / "adapter_metrics.json", metrics)


if __name__ == "__main__":
    main()
