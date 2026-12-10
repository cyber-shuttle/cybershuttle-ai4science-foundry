"""Shared torch code for the embedding adapters: OpenFold's SoloSeq embedding file format, the adapter
training set, its train/validation split, ridge regression and fidelity metrics.

fit_adapter.py and fit_mlp_adapter.py both use these functions, so the two adapters are guaranteed to see the
same split and the same ridge solution (the MLP adapter starts from it)."""
from pathlib import Path

import torch
import torch.nn.functional as F

ESM1B_LAYER = 33        # SoloSeq's data pipeline reads torch.load(<tag>.pt)["representations"][33]
ESM1B_DIM = 1280
SPLIT_SEED = 0          # chain-level 80/20 split of the 2,000 adapter training chains
VAL_FRACTION_DEN = 5    # 1/5 of the chains are held out for choosing the ridge penalty
GRAM_CHUNK = 65536      # residues per chunk when accumulating X^T X (fits a 16 GB GPU for ESM-2 3B)


def load(path):
    """torch.load restricted to tensors and plain containers (no arbitrary pickled code).

    Used for every embedding file, including OpenFold's published reference embeddings downloaded from S3."""
    return torch.load(path, map_location="cpu", weights_only=True)


def embedding_path(data, arm, tag):
    """Where run_pretrained_openfold.py --use_precomputed_alignments looks for a SoloSeq embedding."""
    return Path(data) / "emb" / arm / tag / f"{tag}.pt"


def save_soloseq_embedding(path, tag, emb):
    """Write one embedding in the layout OpenFold's DataPipeline._process_seqemb_features loads."""
    if emb.ndim != 2 or emb.shape[1] != ESM1B_DIM:
        raise ValueError(f"{tag}: SoloSeq expects [L, {ESM1B_DIM}] embeddings, got {tuple(emb.shape)}")
    if not torch.isfinite(emb).all():
        raise ValueError(f"{tag}: embedding contains NaN or Inf")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"label": tag, "representations": {ESM1B_LAYER: emb.float().clone()}}, path)


def load_soloseq_embedding(path):
    return load(path)["representations"][ESM1B_LAYER]


def load_train(data, model):
    """Concatenated per-residue embeddings of the adapter training chains written by embed.py.

    Returns (labels, offsets, emb): chain i occupies rows offsets[i]:offsets[i+1] of emb (float16)."""
    d = load(Path(data) / "adapter" / f"{model}_train.pt")
    return d["labels"], d["offsets"], d["emb"]


def validation_mask(offsets, seed=SPLIT_SEED):
    """Boolean mask over residues: True for the residues of the held-out chains (whole chains, never split)."""
    n_chains = len(offsets) - 1
    order = torch.randperm(n_chains, generator=torch.Generator().manual_seed(seed))
    val = torch.zeros(int(offsets[-1]), dtype=torch.bool)
    for i in order[: n_chains // VAL_FRACTION_DEN].tolist():
        val[offsets[i] : offsets[i + 1]] = True
    return val


def with_bias(x):
    return torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)], 1)


def normal_equations(X, Y, device, chunk=GRAM_CHUNK):
    """G = [X 1]^T [X 1] and C = [X 1]^T Y in float64, accumulated in chunks of residues."""
    G = torch.zeros(X.shape[1] + 1, X.shape[1] + 1, dtype=torch.float64, device=device)
    C = torch.zeros(X.shape[1] + 1, Y.shape[1], dtype=torch.float64, device=device)
    for i in range(0, len(X), chunk):
        x = with_bias(X[i : i + chunk].to(device, torch.float64))
        G += x.T @ x
        C += x.T @ Y[i : i + chunk].to(device, torch.float64)
    return G, C


def ridge_solve(G, C, alpha):
    """Ridge solution W ([d+1, k], last row = bias). Penalty = alpha * mean diagonal of X^T X; bias unpenalized."""
    d = G.shape[0] - 1
    reg = torch.zeros_like(G)
    reg.diagonal()[:d] = alpha * torch.diagonal(G)[:d].mean()
    return torch.linalg.solve(G + reg, C)


def ridge_apply(W, X):
    return (with_bias(X.to(W.device, torch.float64)) @ W).float()


def fidelity(Yhat, Y):
    """R^2 = 1 - SSE/SST (SST around the per-dimension mean of Y) and mean per-residue cosine similarity.

    Computed in the dtype and on the device of the inputs; callers choose both."""
    sse, sst = ((Yhat - Y) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    return {"r2": float(1 - sse / sst), "mean_cosine": float(F.cosine_similarity(Yhat, Y, dim=1).mean())}
