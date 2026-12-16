#!/usr/bin/env python3
"""Draw the figures from the CSV files written by analyze_msa_depth.py.

Needs only matplotlib. On PACE the miniforge module's base Python has it
(the OpenFold environment does not):
  module load miniforge
  python3 scripts/plot_msa_depth.py
Writes analysis/figures/*.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
A = HERE / "analysis"
FIG = A / "figures"
FIG.mkdir(exist_ok=True)
PRIMARY = "a100-7247623"
DEPTHS = ["1", "8", "32", "128", "full"]
# Categorical slots 1-5 of the dataviz reference palette, in fixed order by
# protein length; each protein also gets its own marker shape.
STYLE = {"9OUF_A": ("#257de0", "o"), "6KWC_1": ("#f47230", "s"), "9Q5U_A": ("#00b894", "D"),
         "9NXH_A": ("#f2a600", "^"), "9LB7_A": ("#ee7fac", "v")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6,
                     "legend.frameon": False})


def read(name):
    with open(A / name) as f:
        return list(csv.DictReader(f))


summary = [r for r in read("summary.csv") if r["run"] == PRIMARY or r["depth"] == "full"]
targets = list(STYLE)
length = {r["target"]: r["length"] for r in summary}


def label(t):
    return f"{t} ({length[t]} aa)"


def series(t, key, rows=summary):
    rs = sorted((r for r in rows if r["target"] == t), key=lambda r: DEPTHS.index(r["depth"]))
    return [DEPTHS.index(r["depth"]) for r in rs], [float(r[key]) for r in rs]


# 1. Accuracy and confidence against MSA depth
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for t in targets:
    c, m = STYLE[t]
    for ax, key in zip(axes, ["tm_score", "mean_plddt", "ptm"]):
        x, y = series(t, key)
        ax.plot(x, y, color=c, marker=m, markeredgecolor="white", markeredgewidth=1, label=label(t))
for ax, title, lim in zip(axes, ["TM-score vs experimental structure", "Mean pLDDT (local confidence)",
                                 "pTM (global confidence)"], [(0, 1.02), (0, 102), (0, 1.02)]):
    ax.set_xticks(range(5), ["1", "8", "32", "128", "full"])
    ax.set_xlabel("Sequences kept per alignment file")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylim(*lim)
axes[0].axhline(0.5, color=INK2, lw=1, ls="--")
axes[0].text(4, 0.52, "correct fold", ha="right", va="bottom", color=INK2, fontsize=8)
axes[2].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "msa_depth.png", dpi=200)

# 2. TM-score against effective number of sequences
div = {(r["target"], r["depth"]): float(r["neff80"]) for r in read("msa_diversity.csv")}
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for t in targets:
    c, m = STYLE[t]
    rs = sorted((r for r in summary if r["target"] == t), key=lambda r: DEPTHS.index(r["depth"]))
    xs = [div[(t, r["depth"])] for r in rs]
    ys = [float(r["tm_score"]) for r in rs]
    ax.plot(xs, ys, color=c, marker=m, markeredgecolor="white", markeredgewidth=1, label=label(t))
ax.set_xscale("log")
ax.set_xlabel("Effective sequences seen by the model (Neff, 80% identity)")
ax.set_ylabel("TM-score")
ax.set_ylim(0, 1.02)
ax.axhline(0.5, color=INK2, lw=1, ls="--")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "neff_vs_tm.png", dpi=200)

# 3. Does confidence track accuracy?
res = read("residues.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
for t in targets:
    c, m = STYLE[t]
    rs = [r for r in summary if r["target"] == t]
    ax.scatter([float(r["mean_plddt"]) for r in rs], [float(r["tm_score"]) for r in rs], color=c,
               marker=m, s=40, edgecolors="white", linewidths=1, label=label(t), zorder=3)
ax.set_xlabel("Mean pLDDT")
ax.set_ylabel("TM-score")
ax.set_title("One point per prediction (25 runs)", fontsize=10, color=INK, loc="left")
ax.set_xlim(30, 100)
ax.set_ylim(0, 1.02)
ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
hb = ax.hexbin([float(r["plddt"]) for r in res], [float(r["lddt_ca"]) for r in res], gridsize=35,
               cmap="Blues", mincnt=1, bins="log", linewidths=0.2)
ax.set_xlabel("Per-residue pLDDT")
ax.set_ylabel("Per-residue lDDT-Cα vs experiment")
ax.set_title(f"One cell per bin ({len(res):,} residues)", fontsize=10, color=INK, loc="left")
ax.grid(False)
fig.colorbar(hb, ax=ax, label="Residues (log scale)")
fig.tight_layout()
fig.savefig(FIG / "confidence_vs_accuracy.png", dpi=200)

# 4. A100 vs L40S
rep = read("gpu_reproducibility.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, key, lim in zip(axes, ["tm_score", "mean_plddt"], [(0.25, 1.0), (30, 100)]):
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
    for t in targets:
        c, m = STYLE[t]
        rs = [r for r in rep if r["target"] == t]
        ax.scatter([float(r[f"{key}_a100"]) for r in rs], [float(r[f"{key}_l40s"]) for r in rs],
                   color=c, marker=m, s=40, edgecolors="white", linewidths=1, label=label(t), zorder=3)
    name = "TM-score" if key == "tm_score" else "Mean pLDDT"
    ax.set_xlabel(f"{name}, A100 40GB")
    ax.set_ylabel(f"{name}, L40S 46GB")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "gpu_reproducibility.png", dpi=200)
print(f"wrote 4 figures to {FIG}")
