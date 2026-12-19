#!/usr/bin/env python3
"""Label efficiency: the probes of linear_probe.py, trained with fewer labels.

Job 4 trained every probe on all 16,200 training labels. In practice the
labels are the costly part, and needing few of them is the main promise of
a pretrained model. This script repeats the Clay vs. SatMAE comparison with
1, 2, 5, 10, 25 and 50% of the labels.

For each fraction f and each of 10 random draws:
  - a class-stratified sample of f of the training split trains the probe;
  - a class-stratified sample of f of the validation split chooses C, so
    the label budget also covers model selection;
  - the whole test split (5,400 images) evaluates it.
At 100% there is one draw (the full splits), which reproduces job 4.
Every feature set sees the same draw, so the differences between models
are paired. The probe is linear_probe.py's own code: standardization from
the training sample, logistic regression for C in {0.01, 0.1, 1, 10}, the C
with the best validation accuracy (ties go to the smaller C).

Feature sets: Clay (class token), SatMAE (patch average) and the spectral
statistics, the main inputs of job 4.

Reported per fraction: mean, standard deviation, minimum and maximum test
accuracy over the draws; the paired difference Clay - SatMAE per draw, the
number of draws Clay wins, and an exact two-sided sign test. All draws use
the same test split, so the spread shows the effect of which images were
labeled, not of the test sample.

Writes <results>/label_efficiency.json, label_efficiency.md and
figures/label_efficiency.png.
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split

from linear_probe import C_GRID, fit, standardize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]
DRAWS = 10
SETS = {   # name -> (label, file in --emb or --data, array)
    "clay": ("Clay v1.5", "clay.npz", "cls"),
    "satmae": ("SatMAE", "satmae.npz", "mean"),
    "spectral": ("Spectral statistics", "spectral_stats.npy", None),
}
PAIRS = [("clay", "satmae"), ("clay", "spectral"), ("satmae", "spectral")]
COLORS = {"clay": "#257de0", "satmae": "#f47230", "spectral": "#00b894"}   # categorical slots 1-3
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def stratified_sample(idx, y, fraction, seed):
    if fraction == 1.0:
        return idx
    take, _ = train_test_split(idx, train_size=fraction, stratify=y[idx], random_state=seed)
    return np.sort(take)


def probe(path, y, tr, va, te):
    """Job 4's probe on one draw: returns best C, validation accuracy by C, test predictions, converged."""
    x = np.load(path, mmap_mode="r")
    rows = np.concatenate([tr, va, te])
    xs = standardize(np.asarray(x[rows]), np.arange(len(tr)))      # statistics from the training sample
    ltr, lva, lte = np.split(np.arange(len(rows)), [len(tr), len(tr) + len(va)])
    fits = {c: fit(xs, y[rows], ltr, lva, lte, c) for c in C_GRID}
    best = max(C_GRID, key=lambda c: (fits[c][0], -c))             # same rule as linear_probe.py
    return best, {str(c): fits[c][0] for c in C_GRID}, fits[best][1], not fits[best][2]


def summary(values):
    v = np.asarray(values)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def paired(acc_a, acc_b):
    d = np.asarray(acc_a) - np.asarray(acc_b)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return {"per_draw": d.tolist(), **summary(d), "a_wins": wins, "b_wins": losses,
            "ties": int((d == 0).sum()), "sign_test_p": float(p)}


def plot(results, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    n = np.array([r["train_labels"] for r in results.values()])
    for name, (label, *_) in SETS.items():
        s = [r["summary"][name] for r in results.values()]
        mean = np.array([v["mean"] for v in s]) * 100
        left.fill_between(n, [v["min"] * 100 for v in s], [v["max"] * 100 for v in s],
                          color=COLORS[name], alpha=0.12, linewidth=0)
        left.plot(n, mean, color=COLORS[name], linewidth=2, marker="o", markersize=6,
                  markeredgecolor="white", markeredgewidth=1.5, label=label, solid_capstyle="round")
        left.annotate(f"{label} {mean[-1]:.1f}%", (n[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK)
    left.set_ylabel("test accuracy (%)", color=INK_2, fontsize=9)
    left.set_title("Test accuracy (line: mean of the draws; band: lowest to highest draw)", fontsize=10, color=INK)
    left.legend(frameon=False, fontsize=8, loc="lower right")

    gap = [r["paired"]["clay - satmae"] for r in results.values()]
    for x, g in zip(n, gap):
        right.scatter(np.full(len(g["per_draw"]), x), np.array(g["per_draw"]) * 100, s=16, color=COLORS["clay"],
                      alpha=0.45, linewidths=0)
    right.plot(n, [g["mean"] * 100 for g in gap], color=COLORS["clay"], linewidth=2, marker="o", markersize=6,
               markeredgecolor="white", markeredgewidth=1.5)
    right.axhline(0, color=AXIS, linewidth=1)
    right.set_ylabel("Clay minus SatMAE (percentage points)", color=INK_2, fontsize=9)
    right.set_title("Clay's lead over SatMAE (dots: single draws; line: mean)", fontsize=10, color=INK)

    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks(n, [f"{v:,}" for v in n], fontsize=7, rotation=30)
        ax.minorticks_off()
        ax.set_xlabel("labeled training images (log scale)", color=INK_2, fontsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=7, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    left.set_xlim(n[0] * 0.8, n[-1] * 3.2)          # room for the end labels
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="folder written by prepare_eurosat.py")
    p.add_argument("--emb", required=True, type=Path, help="folder with clay.npz and satmae.npz")
    p.add_argument("--results", required=True, type=Path)
    a = p.parse_args()

    y = np.load(a.data / "labels.npy")
    split = np.load(a.data / "split.npy")
    tr_all, va_all, te = (np.flatnonzero(split == i) for i in range(3))
    draws = {}
    for i, f in enumerate(FRACTIONS):
        seeds = [0] if f == 1.0 else [1000 * i + d for d in range(DRAWS)]
        draws[f] = [(seed, stratified_sample(tr_all, y, f, seed), stratified_sample(va_all, y, f, seed))
                    for seed in seeds]

    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, (_, file, key) in SETS.items():          # one copy on disk; each worker reads only its rows
            x = np.load(a.data / file) if key is None else np.load(a.emb / file)[key]
            paths[name] = Path(tmp) / f"{name}.npy"
            np.save(paths[name], np.ascontiguousarray(x, np.float32))
        dims = {name: np.load(paths[name], mmap_mode="r").shape[1] for name in SETS}
        tasks = sorted(((name, f, d) for name in SETS for f in FRACTIONS for d in range(len(draws[f]))),
                       key=lambda t: -dims[t[0]] * t[1])     # slowest first
        workers = min(len(tasks), int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
        print(f"== {len(tasks)} probes ({len(C_GRID)} fits each) on {workers} parallel workers", flush=True)
        t0 = time.perf_counter()
        out = Parallel(n_jobs=workers)(delayed(probe)(paths[name], y, draws[f][d][1], draws[f][d][2], te)
                                       for name, f, d in tasks)
        print(f"== all probes done in {time.perf_counter() - t0:.0f} s", flush=True)
    done = dict(zip(tasks, out))

    job4 = a.results / "metrics.json"
    job4 = json.loads(job4.read_text())["results"] if job4.exists() else {}
    results = {}
    for f in FRACTIONS:
        n_draws = len(draws[f])
        acc = {name: [float((done[(name, f, d)][2] == y[te]).mean()) for d in range(n_draws)] for name in SETS}
        r = {"fraction": f, "train_labels": len(draws[f][0][1]), "validation_labels": len(draws[f][0][2]),
             "draws": n_draws, "seeds": [s for s, *_ in draws[f]],
             "test_accuracy": acc, "summary": {name: summary(v) for name, v in acc.items()},
             "best_C": {name: [done[(name, f, d)][0] for d in range(n_draws)] for name in SETS},
             "all_converged": {name: all(done[(name, f, d)][3] for d in range(n_draws)) for name in SETS},
             "paired": {f"{x} - {z}": paired(acc[x], acc[z]) for x, z in PAIRS}}
        if f == 1.0 and job4:
            r["matches_job4"] = {name: acc[name][0] == job4[name]["test_accuracy"] for name in SETS}
        results[f"{f:g}"] = r
        g = r["paired"]["clay - satmae"]
        print(f"== {f:>5.0%}  {r['train_labels']:>6,} labels  " +
              "  ".join(f"{name} {r['summary'][name]['mean']:.4f}" for name in SETS) +
              f"  clay-satmae {g['mean'] * 100:+.2f} pts, clay ahead in {g['a_wins']}/{n_draws}", flush=True)

    a.results.mkdir(parents=True, exist_ok=True)
    meta = {"fractions": FRACTIONS, "draws_per_fraction": DRAWS, "C_grid": C_GRID,
            "feature_sets": {k: v[0] for k, v in SETS.items()}, "test_images": int(len(te)),
            "sampling": "class-stratified samples of the training and validation splits, same fraction",
            "parallel_workers": workers, "results": results}
    (a.results / "label_efficiency.json").write_text(json.dumps(meta, indent=2) + "\n")

    rows = ""
    for r in results.values():
        g, several = r["paired"]["clay - satmae"], r["draws"] > 1
        cells = [f"{s['mean'] * 100:.1f}" + (f" ± {s['std'] * 100:.1f}" if several else "")
                 for s in (r["summary"][name] for name in SETS)]
        gap = f"{g['mean'] * 100:+.1f}" + (f" [{g['min'] * 100:+.1f}, {g['max'] * 100:+.1f}]" if several else "")
        rows += (f"| {r['fraction']:.0%} | {r['train_labels']:,} / {r['validation_labels']:,} | "
                 + " | ".join(cells) + f" | {gap} | {g['a_wins']} of {r['draws']} | "
                 + (f"{g['sign_test_p']:.3f}" if several else "-") + " |\n")
    (a.results / "label_efficiency.md").write_text(
        f"# Label efficiency (test split, {len(te)} images; {DRAWS} draws per fraction)\n\n"
        "Test accuracy in %, mean ± standard deviation over the draws. Clay - SatMAE in percentage points, "
        "mean [lowest, highest draw]; sign test: exact, two-sided, over the draws.\n\n"
        "| Labels | Train / validation images | Clay | SatMAE | Spectral | Clay - SatMAE | Clay ahead | Sign test p |\n"
        "|---|---|---|---|---|---|---|---|\n" + rows)
    (a.results / "figures").mkdir(exist_ok=True)
    plot(results, a.results / "figures" / "label_efficiency.png")
    print("LABEL EFFICIENCY COMPLETED")


if __name__ == "__main__":
    main()
