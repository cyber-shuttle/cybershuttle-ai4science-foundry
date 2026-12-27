"""Figures for analyze.py (results/figures/*.png). Plotting only: every number comes from analyze.py's inputs.

- msa_depth_curve.png: OpenFold accuracy vs MSA depth, with the SoloSeq arms as horizontal lines
- per_target_neff.png: per-chain lDDT-Ca with the full MSA and with ESM-1b, against the chain's N_eff
- adapter_scaling.png: adapter fidelity and SoloSeq accuracy for each ESM-2 size
"""
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEPTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
ESM2 = [("35m", 35), ("150m", 150), ("650m", 650), ("3b", 3000)]
B, SEED = 10000, 0  # bootstrap band of the depth curve (its own generator; does not touch analyze.py's stream)

# Chart tokens (dataviz reference palette, light surface; validated: 3 slots pass all-pairs)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def depth_curve(by, tags):
    """Matrix [depth point, target] of lDDT-Ca for N = 1..256 and the full MSA."""
    arms = [f"msa_n{n}" for n in DEPTHS] + ["msa_full"]
    return np.array([[by[a][t]["lddt_ca"] for t in tags] for a in arms])


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(ax, main, sub):
    ax.set_title(main, loc="left", fontsize=11.5, color=INK, fontweight="semibold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def fig_depth(by, tags, summary, fig_dir):
    curve = depth_curve(by, tags)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(tags), (B, len(tags)))
    means = curve.mean(axis=1)
    lo, hi = np.percentile(curve[:, idx].mean(axis=2), [2.5, 97.5], axis=1)
    x = np.array(list(range(len(DEPTHS))) + [len(DEPTHS) + 0.6])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.10, linewidth=0)
    ax.plot(x, means, color=BLUE, lw=1.8, solid_capstyle="round", zorder=3, label="OpenFold with a subsampled MSA (no templates)")
    ax.scatter(x, means, s=34, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    refs = [("soloseq_esm1b", ORANGE, "SoloSeq + ESM-1b, no MSA"),
            ("soloseq_esm2_650m_adapter", AQUA, "SoloSeq + ESM-2 650M via linear adapter, no MSA")]
    for arm, color, label in refs:
        if arm in by:
            m = np.mean([by[arm][t]["lddt_ca"] for t in tags])
            ax.axhline(m, color=color, lw=1.8, zorder=2, label=f"{label}: {m:.3f}")
    eq = summary["equivalent_msa_depth"].get("soloseq_esm1b", {})
    if eq.get("log2_depth") is not None:  # where ESM-1b meets the MSA curve
        ax.scatter([eq["log2_depth"]], [eq["mean_lddt_on_msa109"]], s=60, facecolor=SURFACE, edgecolor=ORANGE,
                   linewidth=2, zorder=5)
        ci = eq.get("equivalent_depth_ci95")
        txt = f"ESM-1b ≈ {eq['equivalent_depth']:.0f} MSA sequences" + (f"\n(95% CI {ci[0]:.0f}–{ci[1]:.0f})" if ci else "")
        ax.annotate(txt, (eq["log2_depth"], eq["mean_lddt_on_msa109"]), xytext=(eq["log2_depth"] - 2.6, 0.93),
                    fontsize=8.5, color=INK2, arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8})
    low = min(lo.min(), 1.0)
    if "soloseq_zeros" in by:  # the two no-information controls are within 0.005 of each other: one line
        z = np.mean([by["soloseq_zeros"][t]["lddt_ca"] for t in tags])
        raw = np.mean([by["soloseq_esm2_650m_raw"][t]["lddt_ca"] for t in tags]) if "soloseq_esm2_650m_raw" in by else None
        low = min(low, z)
        ax.axhline(z, color=MUTED, lw=1.0, zorder=1)
        ax.text(x[1] + 0.15, z - 0.012, f"SoloSeq, zero embedding: {z:.3f}" + (f" (raw ESM-2 650M: {raw:.3f})" if raw else ""),
                color=MUTED, fontsize=8, va="top")
    med_full = int(summary["msa_stats_median_n_seq"])
    ax.set_xticks(x, [str(n) for n in DEPTHS] + [f"full\n(median\n{med_full:,})"])
    ax.set_xlim(-0.4, x[-1] + 0.9)
    ax.set_ylim(max(0.0, math.floor((low - 0.05) * 10) / 10), 1.0)
    ax.set_xlabel("MSA depth N (query + N−1 sampled sequences)", color=INK2, fontsize=9.5)
    ax.set_ylabel("Mean lDDT-Cα (109 CAMEO chains)", color=INK2, fontsize=9.5)
    title(ax, "How many MSA sequences is a protein language model worth?",
          "OpenFold v2.2.0 on 109 CAMEO chains; band = 95% bootstrap CI over targets")
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False, fontsize=8.5, labelcolor=INK2)
    leg.set_zorder(5)
    fig.tight_layout()
    fig.savefig(fig_dir / "msa_depth_curve.png", facecolor=SURFACE)
    plt.close(fig)


def fig_neff(by, tags, neff, fig_dir):
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    xs = np.array([neff[t] for t in tags])
    a = np.array([by["msa_full"][t]["lddt_ca"] for t in tags])
    b = np.array([by["soloseq_esm1b"][t]["lddt_ca"] for t in tags])
    for xi, ai, bi in zip(xs, a, b):
        ax.plot([xi, xi], [ai, bi], color=AXIS, lw=0.8, zorder=1)
    ax.scatter(xs, a, s=26, color=BLUE, edgecolor=SURFACE, linewidth=1.0, zorder=3, label="OpenFold, full MSA")
    ax.scatter(xs, b, s=26, color=ORANGE, edgecolor=SURFACE, linewidth=1.0, zorder=3, label="SoloSeq + ESM-1b (no MSA)")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("MSA depth of the target, N_eff (80% identity, log scale)", color=INK2, fontsize=9.5)
    ax.set_ylabel("lDDT-Cα", color=INK2, fontsize=9.5)
    title(ax, "Per-target accuracy: MSA vs language-model embedding",
          "109 CAMEO chains; a gray segment joins the two predictions of the same chain")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_target_neff.png", facecolor=SURFACE)
    plt.close(fig)


def fig_adapter(by, all_tags, adapter, mlp, fig_dir):
    sizes = [(s, p) for s, p in ESM2 if f"soloseq_esm2_{s}_adapter" in by and f"esm2_{s}" in adapter]
    if not sizes:
        return
    mlp_arm = "soloseq_esm2_650m_mlp_adapter"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=200, facecolor=SURFACE)
    for ax in (a1, a2):
        style(ax)
        ax.set_xscale("log")
        ax.set_xticks([p for _, p in sizes], [s.upper() for s, _ in sizes])
        ax.minorticks_off()
        ax.set_xlabel("ESM-2 model size (parameters)", color=INK2, fontsize=9.5)
    px = [p for _, p in sizes]
    r2 = [adapter[f"esm2_{s}"]["test_181"]["r2"] for s, _ in sizes]
    a1.plot(px, r2, color=BLUE, lw=1.8, zorder=3, label="linear (ridge) adapter")
    a1.scatter(px, r2, s=34, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    for p, v in zip(px, r2):
        a1.text(p, v - 0.03, f"{v:.2f}", color=INK2, fontsize=8.5, ha="center", va="top")
    if mlp:
        v = mlp["test_181"]["r2"]
        a1.scatter([650], [v], s=48, color=AQUA, edgecolor=SURFACE, linewidth=1.2, zorder=5, label="MLP adapter (650M)")
        a1.text(650, v + 0.03, f"{v:.2f}", color=INK2, fontsize=8.5, ha="center", va="bottom")
        a1.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)
    a1.set_ylim(0, 1.0)
    a1.set_ylabel("R² of mapped vs true ESM-1b embedding", color=INK2, fontsize=9.5)
    title(a1, "Adapter fidelity", "map ESM-2 → ESM-1b, scored on the 181 test chains")
    m = [np.mean([by[f"soloseq_esm2_{s}_adapter"][t]["lddt_ca"] for t in all_tags]) for s, _ in sizes]
    a2.plot(px, m, color=BLUE, lw=1.8, zorder=3, label="SoloSeq + ESM-2, linear adapter")
    a2.scatter(px, m, s=34, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    for p, v in zip(px, m):
        a2.text(p, v - 0.025, f"{v:.3f}", color=INK2, fontsize=8.5, ha="center", va="top")
    if mlp_arm in by:  # drawn just right of 650M so it does not hide the ridge point
        v = np.mean([by[mlp_arm][t]["lddt_ca"] for t in all_tags])
        m.append(v)
        a2.scatter([650 * 1.35], [v], s=48, color=AQUA, edgecolor=SURFACE, linewidth=1.2, zorder=5,
                   label=f"SoloSeq + ESM-2 650M, MLP adapter: {v:.3f}")
    if "soloseq_esm1b" in by:
        e1 = np.mean([by["soloseq_esm1b"][t]["lddt_ca"] for t in all_tags])
        a2.axhline(e1, color=ORANGE, lw=1.8, zorder=2, label=f"SoloSeq + ESM-1b (native): {e1:.3f}")
    if "soloseq_zeros" in by:  # the two no-information controls are within 0.006 of each other: one line
        z = np.mean([by["soloseq_zeros"][t]["lddt_ca"] for t in all_tags])
        raw = np.mean([by["soloseq_esm2_650m_raw"][t]["lddt_ca"] for t in all_tags]) if "soloseq_esm2_650m_raw" in by else None
        m.append(z)
        a2.axhline(z, color=MUTED, lw=1.0, zorder=1)
        a2.text(px[0], z + 0.01, f"zero embedding: {z:.3f}" + (f"; raw ESM-2 650M, no adapter: {raw:.3f}" if raw else ""),
                color=MUTED, fontsize=8, va="bottom")
    a2.set_ylim(max(0.0, math.floor((min(m) - 0.05) * 10) / 10), 1.0)
    a2.set_ylabel("Mean lDDT-Cα (181 CAMEO chains)", color=INK2, fontsize=9.5)
    title(a2, "Structure accuracy through the adapter", "SoloSeq weights unchanged; only the embedding source differs")
    a2.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(fig_dir / "adapter_scaling.png", facecolor=SURFACE)
    plt.close(fig)
