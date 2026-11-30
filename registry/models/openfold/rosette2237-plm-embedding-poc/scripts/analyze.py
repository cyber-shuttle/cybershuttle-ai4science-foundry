#!/usr/bin/env python
"""Summaries, paired statistics and figures from results/metrics.csv.

- Per arm and target group: mean lDDT-Ca (95% bootstrap CI), GDT-TS, Ca-RMSD, pLDDT, calibration, GPU time
- Paired difference vs the full-MSA OpenFold run on the 109 MSA targets
- MSA-equivalent depth of each embedding arm: where its mean crosses the MSA-depth curve (log2 interpolation)
- Control: msa_full_rewrite must reproduce the recipe's msa_full predictions byte for byte
- Writes results/summary.json and results/figures/*.png
"""
import csv
import json
import math
import re
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIG = RESULTS / "figures"
DEPTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
EMBEDDING_ARMS = ["soloseq_esm1b", "soloseq_esm2_35m_adapter", "soloseq_esm2_150m_adapter", "soloseq_esm2_650m_adapter",
                  "soloseq_esm2_3b_adapter", "soloseq_esm2_650m_mlp_adapter", "soloseq_esm2_650m_raw", "soloseq_zeros"]
ESM2 = [("35m", 35), ("150m", 150), ("650m", 650), ("3b", 3000)]
B, SEED = 10000, 0

# Chart tokens (dataviz reference palette, light surface; validated: 3 slots pass all-pairs)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def arm_hosts():
    """Node and log of the last run of each PoC arm (GPU speed differs between nodes; predictions do not).
    Superseded runs are in results/logs/troubleshooting/ or have lower job IDs, so the last log per arm wins."""
    hosts = {}
    for f in sorted((RESULTS / "logs").glob("plmpoc-arm-*.out")):
        text = f.read_text()
        m = re.search(r"arm=(\S+) .*host=(\S+)", text)
        if m and "Output written" in text:
            hosts[m.group(1)] = {"host": m.group(2).split(".")[0], "log": f.name,
                                 "gpu": re.search(r"\n(NVIDIA [^,]+),", text).group(1)}
    return hosts


def load():
    rows = [r for r in csv.DictReader(open(RESULTS / "metrics.csv")) if r["lddt_ca"]]
    for r in rows:
        for k in ("lddt_ca", "gdt_ts", "rmsd_ca", "plddt", "inference_s"):
            r[k] = float(r[k])
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["tag"]] = r
    return by


def boot_mean_ci(x, rng):
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def describe(arm_rows, tags, rng):
    rs = [arm_rows[t] for t in tags if t in arm_rows]
    lddt, plddt = np.array([r["lddt_ca"] for r in rs]), np.array([r["plddt"] for r in rs])
    return {"n": len(rs), "n_missing": len(tags) - len(rs), "mean_lddt_ca": float(lddt.mean()),
            "ci95": boot_mean_ci(lddt, rng), "median_lddt_ca": float(np.median(lddt)),
            "frac_lddt_ge_0_7": float((lddt >= 0.7).mean()),
            "mean_gdt_ts": float(np.mean([r["gdt_ts"] for r in rs])),
            "median_rmsd_ca": float(np.median([r["rmsd_ca"] for r in rs])),
            "mean_plddt": float(plddt.mean()), "pearson_plddt_lddt": float(np.corrcoef(plddt, lddt)[0, 1]),
            "median_inference_s": float(np.median([r["inference_s"] for r in rs])),
            "gpu_s_total": float(sum(r["inference_s"] for r in rs))}


def depth_curve(by, tags):
    """Matrix [depth point, target] of lDDT-Ca for N = 1..256 and the full MSA."""
    arms = [f"msa_n{n}" for n in DEPTHS] + ["msa_full"]
    return np.array([[by[a][t]["lddt_ca"] for t in tags] for a in arms])


def crossing(curve_means, m):
    """log2 depth where the (monotone-assumed) curve first reaches m; None outside the measured range."""
    x = list(range(len(DEPTHS)))
    for i in range(len(DEPTHS) - 1):
        lo, hi = curve_means[i], curve_means[i + 1]
        if lo <= m <= hi and hi > lo:
            return x[i] + (m - lo) / (hi - lo)
    return None


def equivalent_depth(curve, values, rng, n_boot=2000):
    means = curve.mean(axis=1)
    point = crossing(means, values.mean())
    relation = "inside 1-256" if point is not None else ("below N=1" if values.mean() < means[0] else "above N=256")
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, curve.shape[1], curve.shape[1])
        c = crossing(curve[:, idx].mean(axis=1), values[idx].mean())
        boots.append(np.nan if c is None else c)
    boots = np.array(boots)
    ok = ~np.isnan(boots)
    out = {"mean_lddt_on_msa109": float(values.mean()), "relation": relation, "log2_depth": point,
           "equivalent_depth": None if point is None else float(2 ** point),
           "bootstrap_fraction_inside_1_to_256": float(ok.mean())}
    if ok.mean() > 0.95:
        out["equivalent_depth_ci95"] = [float(2 ** v) for v in np.percentile(boots[ok], [2.5, 97.5])]
    return out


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


def fig_depth(by, tags, summary):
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
    fig.savefig(FIG / "msa_depth_curve.png", facecolor=SURFACE)
    plt.close(fig)


def fig_neff(by, tags, neff):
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
    fig.savefig(FIG / "per_target_neff.png", facecolor=SURFACE)
    plt.close(fig)


def fig_adapter(by, all_tags, adapter, mlp):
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
    fig.savefig(FIG / "adapter_scaling.png", facecolor=SURFACE)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    by = load()
    manifest = list(csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t"))
    groups = {g: sorted(r["tag"] for r in manifest if r["group"] == g) for g in ("msa109", "post72")}
    groups["all181"] = sorted(groups["msa109"] + groups["post72"])
    msa = {r["tag"]: r for r in csv.DictReader(open(RESULTS / "msa_stats.tsv"), delimiter="\t")}
    neff = {t: float(r["n_eff"]) for t, r in msa.items()}
    read = lambda name: json.loads((RESULTS / name).read_text()) if (RESULTS / name).exists() else {}
    adapter, mlp = read("adapter_metrics.json"), read("adapter_metrics_mlp.json")
    rng = np.random.default_rng(SEED)

    summary = {"arms": {}, "paired_vs_msa_full_msa109": {}, "equivalent_msa_depth": {},
               "arm_runs": arm_hosts(),
               "msa_stats_median_n_seq": float(np.median([int(r["n_seq"]) for r in msa.values()])),
               "msa_stats_median_n_eff": float(np.median(list(neff.values())))}
    for arm, arm_rows in by.items():  # MSA and template arms cover msa109 only; the others all 181 chains
        own = ["msa109"] if arm.startswith("msa") or arm.endswith("templates") else ["msa109", "post72", "all181"]
        summary["arms"][arm] = {g: describe(arm_rows, groups[g], rng) for g in own}

    t109 = groups["msa109"]
    base = np.array([by["msa_full"][t]["lddt_ca"] for t in t109])
    for arm, arm_rows in by.items():
        if arm == "msa_full" or not all(t in arm_rows for t in t109):
            continue
        d = np.array([arm_rows[t]["lddt_ca"] for t in t109]) - base
        summary["paired_vs_msa_full_msa109"][arm] = {
            "mean_diff": float(d.mean()), "ci95": boot_mean_ci(d, rng), "frac_at_least_as_good": float((d >= 0).mean())}

    if "msa_full_rewrite" in by:  # the MSA-rewriting code must not change what the model sees
        same = [by["msa_full_rewrite"][t]["pdb_sha256"] == by["msa_full"][t]["pdb_sha256"] for t in t109]
        summary["control_msa_full_rewrite_byte_identical"] = {"identical": int(sum(same)), "of": len(t109)}

    if all(f"msa_n{n}" in by for n in DEPTHS):
        curve = depth_curve(by, t109)
        for arm in EMBEDDING_ARMS:
            if arm in by:
                vals = np.array([by[arm][t]["lddt_ca"] for t in t109])
                summary["equivalent_msa_depth"][arm] = equivalent_depth(curve, vals, rng)
        fig_depth(by, t109, summary)

    if "soloseq_esm1b" in by:
        gap = np.array([by["msa_full"][t]["lddt_ca"] - by["soloseq_esm1b"][t]["lddt_ca"] for t in t109])
        x = np.log10([neff[t] for t in t109])
        rho, p = stats.spearmanr(x, gap)
        lo = [t for t in t109 if neff[t] < np.percentile(list(neff.values()), 25)]
        summary["soloseq_esm1b_gap_vs_neff"] = {
            "spearman_rho": float(rho), "p_value": float(p),
            "spearman_soloseq_lddt_vs_neff": [float(v) for v in stats.spearmanr(x, [by["soloseq_esm1b"][t]["lddt_ca"] for t in t109])],
            "spearman_msa_lddt_vs_neff": [float(v) for v in stats.spearmanr(x, [by["msa_full"][t]["lddt_ca"] for t in t109])],
            "lowest_quartile_neff": {"n": len(lo), "neff_max": float(max(neff[t] for t in lo)),
                                     "msa_full_mean": float(np.mean([by["msa_full"][t]["lddt_ca"] for t in lo])),
                                     "soloseq_esm1b_mean": float(np.mean([by["soloseq_esm1b"][t]["lddt_ca"] for t in lo])),
                                     "n_soloseq_better": int(sum(by["soloseq_esm1b"][t]["lddt_ca"] > by["msa_full"][t]["lddt_ca"] for t in lo))},
            "n_soloseq_better_all": int((gap < 0).sum())}
        fig_neff(by, t109, neff)

        # Triage policy: keep the MSA-free prediction when SoloSeq is confident, else build the MSA
        policy = {}
        for tau in (50, 60, 70, 75, 80, 85, 90):
            use_msa = [by["soloseq_esm1b"][t]["plddt"] < tau for t in t109]
            hybrid = [by["msa_full"][t]["lddt_ca"] if m else by["soloseq_esm1b"][t]["lddt_ca"] for t, m in zip(t109, use_msa)]
            policy[str(tau)] = {"frac_needing_msa": float(np.mean(use_msa)), "mean_lddt_ca": float(np.mean(hybrid)),
                                "diff_vs_all_msa": float(np.mean(hybrid) - base.mean())}
        summary["triage_soloseq_plddt_then_msa"] = policy
    fig_adapter(by, groups["all181"], adapter, mlp)

    # Each ESM-2 arm (and the controls) vs native ESM-1b SoloSeq, paired per chain
    if "soloseq_esm1b" in by:
        summary["paired_vs_soloseq_esm1b"] = {}
        for arm in sorted(a for a in by if a.startswith("soloseq_esm2") or a == "soloseq_zeros"):
            summary["paired_vs_soloseq_esm1b"][arm] = {}
            for g in ("msa109", "post72", "all181"):
                d = np.array([by[arm][t]["lddt_ca"] - by["soloseq_esm1b"][t]["lddt_ca"] for t in groups[g]])
                summary["paired_vs_soloseq_esm1b"][arm][g] = {
                    "mean_diff": float(d.mean()), "ci95": boot_mean_ci(d, rng), "frac_better": float((d > 0).mean())}
        if "soloseq_esm2_650m_mlp_adapter" in by:
            d = np.array([by["soloseq_esm2_650m_mlp_adapter"][t]["lddt_ca"] - by["soloseq_esm2_650m_adapter"][t]["lddt_ca"]
                          for t in groups["all181"]])
            summary["paired_mlp_minus_ridge_650m_all181"] = {"mean_diff": float(d.mean()), "ci95": boot_mean_ci(d, rng)}

    # The MSA-poor end of the test set, target by target
    cols = ["msa_n1", "msa_full", "soloseq_esm1b", "soloseq_esm2_3b_adapter", "soloseq_esm1b_templates"]
    summary["low_neff_targets"] = [
        {"tag": t, "length": int(msa[t]["length"]), "n_seq": int(msa[t]["n_seq"]), "n_eff": neff[t],
         **{c: round(by[c][t]["lddt_ca"], 3) for c in cols if c in by},
         "soloseq_esm1b_plddt": round(by["soloseq_esm1b"][t]["plddt"], 1) if "soloseq_esm1b" in by else None}
        for t in sorted(t109, key=lambda t: neff[t]) if neff[t] < 100]

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{'arm':28s} {'group':7s} {'n':>4s} {'lDDT-Ca':>8s} {'95% CI':>17s} {'GDT-TS':>7s} {'RMSD':>6s} {'pLDDT':>6s} {'r':>5s} {'s/target':>8s}")
    for arm, gs in summary["arms"].items():
        for g, s in gs.items():
            print(f"{arm:28s} {g:7s} {s['n']:4d} {s['mean_lddt_ca']:8.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] "
                  f"{s['mean_gdt_ts']:7.3f} {s['median_rmsd_ca']:6.2f} {s['mean_plddt']:6.1f} {s['pearson_plddt_lddt']:5.2f} {s['median_inference_s']:8.2f}")
    for k in ("paired_vs_msa_full_msa109", "equivalent_msa_depth", "control_msa_full_rewrite_byte_identical",
              "soloseq_esm1b_gap_vs_neff", "triage_soloseq_plddt_then_msa", "paired_vs_soloseq_esm1b",
              "paired_mlp_minus_ridge_650m_all181", "low_neff_targets"):
        print(k, json.dumps(summary.get(k), indent=1))


if __name__ == "__main__":
    main()
