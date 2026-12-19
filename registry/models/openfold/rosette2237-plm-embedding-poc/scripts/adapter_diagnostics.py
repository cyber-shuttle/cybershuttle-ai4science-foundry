#!/usr/bin/env python
"""Why does a low-R^2 adapter still work? Fidelity of each SoloSeq input, in raw space and as SoloSeq sees it.

- Reads exactly what each SoloSeq arm was given ($POC_DATA/emb/<arm>/<tag>/<tag>.pt, 181 test chains)
- Raw space: R^2 and mean cosine vs the true ESM-1b embedding (1,280 dims)
- SoloSeq's view: the embedding enters SoloSeq only through three linear layers of its input embedder
  (linear_preemb_m: 1280 -> 256 for the MSA row; linear_preemb_z_i / _z_j: 1280 -> 128 each for the pair stream).
  R^2 is recomputed after projecting both embeddings through these 512 stacked weight rows, loaded the same way
  run_pretrained_openfold.py loads the checkpoint.
- ESM-1b variance concentration across dimensions, and how much of it SoloSeq's projection keeps
- Writes adapter_diagnostics.json in $POC_RESULTS (CPU, ~6 GB RAM: too much for an ICE login node)

Usage (after 'source scripts/config.sh && activate_env'): python scripts/adapter_diagnostics.py
"""
import json
import os

import torch

from poc_adapters import embedding_path, fidelity, load_soloseq_embedding
from poc_common import env_path, load_manifest, results_dir, write_json

ARMS = ["esm2_35m_adapter", "esm2_150m_adapter", "esm2_650m_adapter", "esm2_3b_adapter", "esm2_650m_mlp_adapter",
        "esm2_650m_raw", "zeros"]
SOLOSEQ_CHECKPOINT = "openfold_soloseq_params/seq_model_esm1b_ptm.pt"


def soloseq_input_projection(weights):
    """The 512 x 1280 matrix through which SoloSeq reads the embedding (checkpoint is sha256-verified by setup_poc.sh)."""
    from openfold.config import model_config
    from openfold.model.model import AlphaFold
    from openfold.utils.import_weights import import_openfold_weights_

    model = AlphaFold(model_config("seq_model_esm1b_ptm"))
    d = torch.load(weights / SOLOSEQ_CHECKPOINT, map_location="cpu", weights_only=False)  # trusted, checksummed
    if "ema" in d:  # same handling as openfold/utils/script_utils.py
        d = d["ema"]["params"]
    import_openfold_weights_(model=model, state_dict=d)
    e = model.input_embedder
    return torch.cat([e.linear_preemb_m.weight, e.linear_preemb_z_i.weight, e.linear_preemb_z_j.weight]).detach().double()


def main():
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    data, weights, results = env_path("POC_DATA"), env_path("POC_WEIGHTS"), results_dir()
    tags = sorted(r["tag"] for r in load_manifest(results))
    load = lambda arm: torch.cat([load_soloseq_embedding(embedding_path(data, arm, t)) for t in tags]).double()
    Y = load("esm1b")
    P = soloseq_input_projection(weights)  # (512, 1280)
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
        if not embedding_path(data, arm, tags[0]).exists():
            print(f"note: {arm} has no embeddings in {data / 'emb'}; skipped", flush=True)
            continue
        Yhat = load(arm)
        out["arms"][arm] = {"raw_space": fidelity(Yhat, Y), "soloseq_projection": fidelity(Yhat @ P.T, Yp)}
        print(arm, json.dumps(out["arms"][arm]), flush=True)
        del Yhat
    write_json(results / "adapter_diagnostics.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))


if __name__ == "__main__":
    main()
