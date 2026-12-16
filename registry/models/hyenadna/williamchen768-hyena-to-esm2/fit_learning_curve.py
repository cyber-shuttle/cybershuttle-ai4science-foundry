"""Learning curve: does the HyenaDNA -> ESM-2 adapter keep improving with more training genes?

Uses the same data, family-aware splits and ridge adapter as fit_adapter.py. For each random split the
test genes stay fixed and the adapter is trained on nested subsets of the training genes (100, 200, ...).
Three inputs are compared (HyenaDNA, codon frequencies, both) plus a shuffled-pairs control.
Because every input is scored on the same splits and subsets, we also report the gap
"HyenaDNA + codon frequencies" minus "codon frequencies" split by split.

Usage:
    python fit_learning_curve.py --hyena outputs/run_X/embeddings.pt --esm outputs/run_Y/esm2_embeddings.pt \\
        --manifest data2000/genes_manifest.tsv --cds data2000/genes_cds.fasta --protein data2000/genes_protein.fasta
"""
import argparse
import json
import os
import time

import numpy as np

import fit_adapter as fa
from config import OUT_DIR

CONTROL = "HyenaDNA, shuffled pairs (control)"
METHODS = ["HyenaDNA embedding", "Codon frequencies", "HyenaDNA + codon frequencies", CONTROL]


def run_curve(H, Y, codon, proteins, args):
    n = len(Y)
    groups = fa.family_groups(proteins, args.kmer, args.jaccard)
    usable = [m for m in sorted(set(args.sizes)) if m <= int(0.6 * n)]
    keys = [str(m) for m in usable] + ["all"]
    results = {meth: {k: [] for k in keys} for meth in METHODS}
    sizes_used = {k: [] for k in keys}
    sets = {"HyenaDNA embedding": H, "Codon frequencies": codon,
            "HyenaDNA + codon frequencies": np.column_stack([H, codon])}
    for s in range(args.n_splits):
        rng = np.random.default_rng(args.seed + s)
        tr, te = fa.group_split(groups, args.test_frac, rng)
        order = rng.permutation(tr)                   # nested training subsets: order[:m]
        Yte = Y[te]
        for key, m in zip(keys, usable + [len(tr)]):
            sub = order[:m]
            gsub = groups[sub]
            mu = Y[sub].mean(0)
            sizes_used[key].append(int(m))
            for meth, X in sets.items():
                pred, alpha = fa.fit_predict(X[sub], Y[sub], X[te], gsub, args.folds, rng)
                met = fa.score(Yte, pred, mu)
                met["alpha"] = alpha
                results[meth][key].append(met)
            perm = rng.permutation(m)
            pred, alpha = fa.fit_predict(H[sub], Y[sub][perm], H[te], gsub, args.folds, rng)
            met = fa.score(Yte, pred, mu)
            met["alpha"] = alpha
            results[CONTROL][key].append(met)
        print(f"split {s + 1}/{args.n_splits}: {len(tr)} train, {len(te)} test genes", flush=True)
    return keys, results, sizes_used


def gap(results, keys, metric="r2"):
    """Per-split difference (HyenaDNA + codon) - codon, for every training size."""
    out = {}
    for k in keys:
        a = np.array([r[metric] for r in results["HyenaDNA + codon frequencies"][k]])
        b = np.array([r[metric] for r in results["Codon frequencies"][k]])
        out[k] = (a - b).tolist()
    return out


def format_tables(keys, results, sizes_used, n_test):
    def cell(meth, k, metric, pct=False):
        v = np.array([r[metric] for r in results[meth][k]], dtype=float) * (100 if pct else 1)
        return f"{v.mean():.1f} +- {v.std():.1f}" if pct else f"{v.mean():+.3f} +- {v.std():.3f}"

    head_sizes = [str(int(np.mean(sizes_used[k]))) if k == "all" else k for k in keys]
    w = max(len(m) for m in METHODS) + 2
    lines = []
    for title, metric, pct in [("R2 on held-out genes", "r2", False), ("Correct protein found % (top-1)", "top1", True)]:
        lines.append(f"{title}, by number of training genes")
        lines.append(f"{'':<{w}}" + "".join(f"{('n=' + s):>16}" for s in head_sizes))
        for meth in METHODS:
            lines.append(f"{meth:<{w}}" + "".join(f"{cell(meth, k, metric, pct):>16}" for k in keys))
        lines.append("")
    g = gap(results, keys, "r2")
    lines.append("Gap (HyenaDNA + codon) minus (codon), R2, split by split")
    lines.append(f"{'mean +- std':<{w}}" + "".join(f"{np.mean(g[k]):+.3f} +- {np.std(g[k]):.3f}".rjust(16) for k in keys))
    lines.append(f"{'splits with gap > 0':<{w}}" + "".join(f"{sum(x > 0 for x in g[k])}/{len(g[k])}".rjust(16) for k in keys))
    lines.append(f"(retrieval chance is about {100.0 / n_test:.1f}% top-1)")
    return "\n".join(lines)


def make_plot(keys, results, sizes_used, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                            # plotting is optional
        print("skipping plot:", e)
        return
    xs = [float(np.mean(sizes_used[k])) for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, ylabel, scale in [(axes[0], "r2", "R2 (held-out genes)", 1),
                                      (axes[1], "top1", "Correct protein found (%)", 100)]:
        for meth in METHODS:
            m = np.array([np.mean([r[metric] for r in results[meth][k]]) for k in keys]) * scale
            sd = np.array([np.std([r[metric] for r in results[meth][k]]) for k in keys]) * scale
            ax.plot(xs, m, marker="o", label=meth, linestyle="--" if meth == CONTROL else "-")
            ax.fill_between(xs, m - sd, m + sd, alpha=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("Training genes")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("Saved", path)


def main():
    d = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyena", required=True)
    ap.add_argument("--esm", required=True)
    ap.add_argument("--manifest", default=os.path.join(d, "data", "genes_manifest.tsv"))
    ap.add_argument("--cds", default=os.path.join(d, "data", "genes_cds.fasta"))
    ap.add_argument("--protein", default=os.path.join(d, "data", "genes_protein.fasta"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400, 800])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--kmer", type=int, default=3)
    ap.add_argument("--jaccard", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    names, H, Y, gc, length, codon, aa, proteins = fa.load_inputs(args)
    print(f"loaded {len(names)} genes: HyenaDNA {H.shape[1]}-d, ESM-2 {Y.shape[1]}-d")
    keys, results, sizes_used = run_curve(H, Y, codon, proteins, args)
    n_test = int(round(args.test_frac * len(names)))
    table = format_tables(keys, results, sizes_used, n_test)
    print("\n" + table)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "learning_curve_results.txt"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(OUT_DIR, "learning_curve_results.json"), "w") as f:
        json.dump({"settings": vars(args), "sizes_used": sizes_used, "results": results,
                   "gap_r2_per_split": gap(results, keys, "r2"), "seconds": time.time() - start}, f, indent=2)
    make_plot(keys, results, sizes_used, os.path.join(OUT_DIR, "learning_curve.png"))
    print(f"Saved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
