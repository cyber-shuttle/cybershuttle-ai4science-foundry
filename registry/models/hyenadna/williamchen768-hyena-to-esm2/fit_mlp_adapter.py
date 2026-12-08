"""Does a small neural network predict ESM-2 vectors better than the ridge (linear) adapter?

Uses the same data, family-aware splits (same seeds) and scoring as fit_adapter.py, so numbers
can be compared split by split. For each split and each input (HyenaDNA, codon frequencies,
HyenaDNA + codon frequencies) it fits:
  - ridge regression (the adapter used everywhere else)
  - ridge plus a small neural network: ridge makes the base prediction, and a one-hidden-layer
    network learns a correction on top of it from out-of-fold ridge residuals. The number of
    training epochs can be zero, in which case the result is exactly ridge. So the difference
    between the two rows is what the nonlinear part adds, and it cannot do worse than ridge by
    construction (apart from noise in choosing the epoch count).
Settings (dropout, weight decay) and the number of epochs are chosen by grouped cross-validation on the
training genes only. The test genes are never used for choosing anything. A shuffled-pairs control checks
that the network does not score above zero when the pairing is random.

Usage:
    python fit_mlp_adapter.py --hyena outputs/run_X/embeddings.pt --esm outputs/run_Y/esm2_embeddings.pt \\
        --manifest data2000/genes_manifest.tsv --cds data2000/genes_cds.fasta --protein data2000/genes_protein.fasta
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
from torch import nn

import fit_adapter as fa
from config import OUT_DIR

CONTROL = "Ridge + neural net, HyenaDNA, shuffled pairs (control)"
INPUTS = ["HyenaDNA embedding", "Codon frequencies", "HyenaDNA + codon frequencies"]
ROWS = []
for _i in INPUTS:
    ROWS += [f"Ridge: {_i}", f"Ridge + neural net: {_i}"]
ROWS.append(CONTROL)

HIDDEN = 512
LR = 2e-3
BATCH = 256
GRID = {"dropout": [0.1, 0.5], "weight_decay": [1e-2, 1e-1]}


class Correction(nn.Module):
    """One hidden layer. The output layer starts at zero, so before any training the correction is zero (= plain ridge)."""

    def __init__(self, d_in, d_out, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def train(A, Y, cfg, epochs, seed, val=None):
    """Train on (A, Y) for `epochs` epochs. If val=(Av, Yv) is given, also return the validation MSE before training and after every epoch."""
    torch.manual_seed(seed)
    model = Correction(A.shape[1], Y.shape[1], HIDDEN, cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    curve = []
    n = len(A)
    if val is not None:
        curve.append(float((val[1] ** 2).mean()))     # epoch 0: correction is zero, error = ridge error
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = ((model(A[idx]) - Y[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        if val is not None:
            model.eval()
            with torch.no_grad():
                curve.append(float(((model(val[0]) - val[1]) ** 2).mean()))
    return model, curve


def mlp_fit_predict(Xtr, Ytr, Xte, groups_tr, args, rng, seed):
    """Ridge base prediction plus a neural-network correction. Returns (ridge-only prediction, ridge + correction, settings)."""
    alpha = fa.choose_alpha(Xtr, Ytr, groups_tr, args.folds, rng)
    fold = fa.group_folds(groups_tr, args.folds, rng)
    oof = np.zeros_like(Ytr)                              # out-of-fold ridge predictions on the training genes
    for f in range(args.folds):
        tr, va = fold != f, fold == f
        if tr.sum() == 0 or va.sum() == 0:
            continue
        A, B = fa.standardize(Xtr[tr], Xtr[va])
        m = Ytr[tr].mean(0)
        oof[va] = B @ fa.ridge_fit(A, Ytr[tr] - m, alpha) + m
    resid = Ytr - oof
    scale = float(resid.std())
    R = torch.tensor(resid / scale, dtype=torch.float32)

    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    best = (np.inf, None, 0)
    for cfg in cfgs:
        total, used = np.zeros(args.epochs + 1), 0
        for f in range(args.folds):
            tr, va = fold != f, fold == f
            if tr.sum() == 0 or va.sum() == 0:
                continue
            A, B = fa.standardize(Xtr[tr], Xtr[va])
            _, curve = train(torch.tensor(A, dtype=torch.float32), R[torch.tensor(tr)], cfg, args.epochs, seed,
                             val=(torch.tensor(B, dtype=torch.float32), R[torch.tensor(va)]))
            total += np.array(curve)
            used += 1
        total /= max(used, 1)
        e = int(np.argmin(total))
        if total[e] < best[0]:
            best = (float(total[e]), cfg, e)
    _, cfg, epochs = best

    A, B = fa.standardize(Xtr, Xte)
    mu = Ytr.mean(0)
    base = B @ fa.ridge_fit(A, Ytr - mu, alpha) + mu
    if epochs == 0:
        return base, base, {**cfg, "epochs": 0, "alpha": alpha}
    model, _ = train(torch.tensor(A, dtype=torch.float32), R, cfg, epochs, seed)
    model.eval()
    with torch.no_grad():
        corr = model(torch.tensor(B, dtype=torch.float32)).double().numpy() * scale
    return base, base + corr, {**cfg, "epochs": epochs, "alpha": alpha}


def run(H, Y, codon, proteins, args):
    n = len(Y)
    groups = fa.family_groups(proteins, args.kmer, args.jaccard)
    sets = {"HyenaDNA embedding": H, "Codon frequencies": codon,
            "HyenaDNA + codon frequencies": np.column_stack([H, codon])}
    results = {r: [] for r in ROWS}
    for s in range(args.n_splits):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + s)
        tr, te = fa.group_split(groups, args.test_frac, rng)   # identical to fit_adapter.py for the same seed
        Ytr, Yte, mu = Y[tr], Y[te], Y[tr].mean(0)
        gtr = groups[tr]
        for name, X in sets.items():
            base, pred, hp = mlp_fit_predict(X[tr], Ytr, X[te], gtr, args, rng, args.seed + s)
            m = fa.score(Yte, base, mu)
            m["alpha"] = hp["alpha"]
            results[f"Ridge: {name}"].append(m)
            m = fa.score(Yte, pred, mu)
            m["hyperparameters"] = hp
            results[f"Ridge + neural net: {name}"].append(m)
        perm = rng.permutation(len(tr))
        _, pred, hp = mlp_fit_predict(H[tr], Ytr[perm], H[te], gtr, args, rng, args.seed + s)
        m = fa.score(Yte, pred, mu)
        m["hyperparameters"] = hp
        results[CONTROL].append(m)
        print(f"split {s + 1}/{args.n_splits}: {len(tr)} train, {len(te)} test genes ({time.time() - t0:.0f}s)", flush=True)
    return results


def paired(results, a, b, metric):
    return np.array([x[metric] for x in results[a]]) - np.array([x[metric] for x in results[b]])


def format_table(results, n_test):
    w = max(len(r) for r in ROWS) + 2
    cols = [("R2", "r2", False), ("Cosine", "cos", False), ("Top-1 %", "top1", True), ("Top-5 %", "top5", True)]
    lines = [f"{'Input features':<{w}}" + "".join(f"{c[0]:>16}" for c in cols), "-" * (w + 16 * len(cols))]
    for r in ROWS:
        cells = []
        for _, k, pct in cols:
            v = np.array([x[k] for x in results[r]]) * (100 if pct else 1)
            cells.append((f"{v.mean():.1f} +- {v.std():.1f}" if pct else f"{v.mean():+.3f} +- {v.std():.3f}").rjust(16))
        lines.append(f"{r:<{w}}" + "".join(cells))
    lines.append(f"(retrieval chance is about {100.0 / n_test:.1f}% top-1)")
    lines.append("")
    lines.append("Ridge + neural net minus ridge alone, same input, split by split")
    lines.append(f"{'':<{w}}{'R2 mean +- std':>20}{'splits > 0':>12}{'top-1 pts':>14}")
    for name in INPUTS:
        d = paired(results, f"Ridge + neural net: {name}", f"Ridge: {name}", "r2")
        t = paired(results, f"Ridge + neural net: {name}", f"Ridge: {name}", "top1") * 100
        lines.append(f"{name:<{w}}{f'{d.mean():+.3f} +- {d.std():.3f}':>20}{f'{int((d > 0).sum())}/{len(d)}':>12}{f'{t.mean():+.1f}':>14}")
    lines.append("")
    lines.append("Does HyenaDNA still add to codon frequencies with the neural net added? (HyenaDNA + codon) minus codon")
    for kind in ["Ridge", "Ridge + neural net"]:
        d = paired(results, f"{kind}: HyenaDNA + codon frequencies", f"{kind}: Codon frequencies", "r2")
        lines.append(f"{kind:<{w}}{f'{d.mean():+.3f} +- {d.std():.3f}':>20}{f'{int((d > 0).sum())}/{len(d)}':>12}")
    return "\n".join(lines)


def main():
    d = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyena", required=True)
    ap.add_argument("--esm", required=True)
    ap.add_argument("--manifest", default=os.path.join(d, "data", "genes_manifest.tsv"))
    ap.add_argument("--cds", default=os.path.join(d, "data", "genes_cds.fasta"))
    ap.add_argument("--protein", default=os.path.join(d, "data", "genes_protein.fasta"))
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--kmer", type=int, default=3)
    ap.add_argument("--jaccard", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    names, H, Y, gc, length, codon, aa, proteins = fa.load_inputs(args)
    print(f"loaded {len(names)} genes: HyenaDNA {H.shape[1]}-d, ESM-2 {Y.shape[1]}-d", flush=True)
    results = run(H, Y, codon, proteins, args)
    n_test = int(round(args.test_frac * len(names)))
    table = format_table(results, n_test)
    print("\n" + table)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "mlp_adapter_results.txt"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(OUT_DIR, "mlp_adapter_results.json"), "w") as f:
        json.dump({"settings": vars(args), "grid": GRID, "hidden": HIDDEN, "lr": LR, "batch": BATCH,
                   "results": results, "seconds": time.time() - start}, f, indent=2)
    print(f"\nSaved {OUT_DIR}/mlp_adapter_results.txt and mlp_adapter_results.json")


if __name__ == "__main__":
    main()
