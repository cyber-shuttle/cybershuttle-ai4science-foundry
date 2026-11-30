#!/usr/bin/env python
"""Why does a low-R^2 adapter still work? Fidelity of each SoloSeq input, in raw space and as SoloSeq sees it.

- Reads exactly what each SoloSeq arm was given ($POC_DATA/emb/<arm>/<tag>/<tag>.pt, 181 test chains)
- Raw space: R^2 and mean cosine vs the true ESM-1b embedding (1,280 dims)
- SoloSeq's view: the embedding enters SoloSeq only through three linear layers of its input embedder
  (linear_preemb_m: 1280 -> 256 for the MSA row; linear_preemb_z_i / _z_j: 1280 -> 128 each for the pair stream).
  R^2 is recomputed after projecting both embeddings through these 512 stacked weight rows, loaded the same way
  run_pretrained_openfold.py loads the checkpoint.
- ESM-1b variance concentration across dimensions, and how much of it SoloSeq's projection keeps
- Writes results/adapter_diagnostics.json (CPU, ~6 GB RAM)
"""
import csv
import json
import os
from pathlib import Path

import torch
from openfold.config import model_config
from openfold.model.model import AlphaFold
from openfold.utils.import_weights import import_openfold_weights_

POC_DATA, POC_WEIGHTS = Path(os.environ["POC_DATA"]), Path(os.environ["POC_WEIGHTS"])
RESULTS = Path(__file__).resolve().parents[1] / "results"
ARMS = ["esm2_35m_adapter", "esm2_150m_adapter", "esm2_650m_adapter", "esm2_3b_adapter", "esm2_650m_mlp_adapter",
        "esm2_650m_raw", "zeros"]


def soloseq_input_projection():
    model = AlphaFold(model_config("seq_model_esm1b_ptm"))
    d = torch.load(POC_WEIGHTS / "openfold_soloseq_params" / "seq_model_esm1b_ptm.pt", map_location="cpu")
    if "ema" in d:  # same handling as openfold/utils/script_utils.py
        d = d["ema"]["params"]
    import_openfold_weights_(model=model, state_dict=d)
    e = model.input_embedder
    return torch.cat([e.linear_preemb_m.weight, e.linear_preemb_z_i.weight, e.linear_preemb_z_j.weight]).detach().double()


def fidelity(Yhat, Y):
    sse, sst = ((Yhat - Y) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    return {"r2": float(1 - sse / sst),
            "mean_cosine": float(torch.nn.functional.cosine_similarity(Yhat, Y, dim=1).mean())}


def main():
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    tags = sorted(r["tag"] for r in csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t"))
    load = lambda arm: torch.cat([torch.load(POC_DATA / "emb" / arm / t / f"{t}.pt")["representations"][33]
                                  for t in tags]).double()
    Y = load("esm1b")
    P = soloseq_input_projection()  # (512, 1280)
    Yp = Y @ P.T
    var = Y.var(0)
    order = torch.argsort(var, descending=True)
    share = var[order].cumsum(0) / var.sum()
    # Share of ESM-1b's per-residue variance that survives SoloSeq's projection, relative to a random 512-row projection
    Yc = Y - Y.mean(0)
    energy = lambda M: float(((Yc @ M.T) ** 2).sum() / (Yc ** 2).sum() / (M ** 2).sum() * M.shape[1])
    rnd = torch.randn(P.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    out = {"n_residues": len(Y), "projection_rows": P.shape[0],
           "esm1b_variance_share_top_dims": {str(k): float(share[k - 1]) for k in (1, 10, 50, 128, 512)},
           "variance_gain_soloseq_projection_vs_random": energy(P) / energy(rnd), "arms": {}}
    for arm in ARMS:
        Yhat = load(arm)
        out["arms"][arm] = {"raw_space": fidelity(Yhat, Y), "soloseq_projection": fidelity(Yhat @ P.T, Yp)}
        print(arm, json.dumps(out["arms"][arm]), flush=True)
        del Yhat
    (RESULTS / "adapter_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))


if __name__ == "__main__":
    main()
