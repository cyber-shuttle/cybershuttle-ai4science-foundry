#!/usr/bin/env python
"""Summaries, paired statistics and figures from metrics.csv.

- Per arm and target group: mean lDDT-Ca (95% bootstrap CI), GDT-TS, Ca-RMSD, pLDDT, calibration, GPU time
- Paired difference vs the full-MSA OpenFold run on the 109 MSA targets
- MSA-equivalent depth of each embedding arm: where its mean crosses the MSA-depth curve (log2 interpolation)
- Control: msa_full_rewrite must reproduce the recipe's msa_full predictions byte for byte
- Writes summary.json and figures/*.png in $POC_RESULTS (plots: figures.py)

All bootstrap CIs draw from one generator (seed 0) in a fixed order, so summary.json is reproducible as long as
the set of arms in metrics.csv is unchanged; adding an arm shifts the CIs computed after it in the third decimal.

Usage (CPU; after 'source scripts/config.sh && activate_env'): python scripts/analyze.py
"""
import json
import re

import numpy as np
from scipy import stats

import figures
from figures import DEPTHS, depth_curve
from poc_common import LOGS, arm_groups, load_arms, read_csv, read_json, read_tsv, results_dir, test_groups, write_json

EMBEDDING_ARMS = ["soloseq_esm1b", "soloseq_esm2_35m_adapter", "soloseq_esm2_150m_adapter", "soloseq_esm2_650m_adapter",
                  "soloseq_esm2_3b_adapter", "soloseq_esm2_650m_mlp_adapter", "soloseq_esm2_650m_raw", "soloseq_zeros"]
B, SEED = 10000, 0
TRIAGE_THRESHOLDS = (50, 60, 70, 75, 80, 85, 90)


def arm_hosts(logs=LOGS):
    """Node and log of the last run of each PoC arm (GPU speed differs between nodes; predictions do not).
    Superseded runs are in results/logs/troubleshooting/ or have lower job IDs, so the last log per arm wins."""
    hosts = {}
    for f in sorted(logs.glob("plmpoc-arm-*.out")):
        text = f.read_text()
        m = re.search(r"arm=(\S+) .*host=(\S+)", text)
        if m and "Output written" in text:
            gpu = re.search(r"\n(NVIDIA [^,]+),", text)
            hosts[m.group(1)] = {"host": m.group(2).split(".")[0], "log": f.name, "gpu": gpu.group(1) if gpu else None}
    return hosts


def load(results):
    """{arm: {tag: row}} for every scored prediction in metrics.csv (missing predictions are left out)."""
    rows = [r for r in read_csv(results / "metrics.csv") if r["lddt_ca"]]
    for r in rows:
        for k in ("lddt_ca", "gdt_ts", "rmsd_ca", "plddt", "inference_s"):
            r[k] = float(r[k]) if r[k] != "" else float("nan")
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


def main():
    results = results_dir()
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    by = load(results)
    if "msa_full" not in by:
        raise SystemExit("metrics.csv has no msa_full rows: the recipe's canonical run is needed as the baseline")
    registry = load_arms()
    unknown = sorted(set(by) - set(registry))
    if unknown:
        raise SystemExit(f"arms in metrics.csv but not in config/arms.tsv: {unknown}")
    groups = test_groups(read_tsv(results / "poc_manifest.tsv"))
    msa = {r["tag"]: r for r in read_tsv(results / "msa_stats.tsv")}
    neff = {t: float(r["n_eff"]) for t, r in msa.items()}
    adapter = read_json(results / "adapter_metrics.json", default={})
    mlp = read_json(results / "adapter_metrics_mlp.json", default={})
    rng = np.random.default_rng(SEED)

    summary = {"arms": {}, "paired_vs_msa_full_msa109": {}, "equivalent_msa_depth": {},
               "arm_runs": arm_hosts(),
               "msa_stats_median_n_seq": float(np.median([int(r["n_seq"]) for r in msa.values()])),
               "msa_stats_median_n_eff": float(np.median(list(neff.values())))}
    for arm, arm_rows in by.items():  # MSA and template arms cover msa109 only; the others all 181 chains
        summary["arms"][arm] = {g: describe(arm_rows, groups[g], rng) for g in arm_groups(registry[arm])}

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
        figures.fig_depth(by, t109, summary, fig_dir)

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
        figures.fig_neff(by, t109, neff, fig_dir)

        # Triage policy: keep the MSA-free prediction when SoloSeq is confident, else build the MSA
        policy = {}
        for tau in TRIAGE_THRESHOLDS:
            use_msa = [by["soloseq_esm1b"][t]["plddt"] < tau for t in t109]
            hybrid = [by["msa_full"][t]["lddt_ca"] if m else by["soloseq_esm1b"][t]["lddt_ca"] for t, m in zip(t109, use_msa)]
            policy[str(tau)] = {"frac_needing_msa": float(np.mean(use_msa)), "mean_lddt_ca": float(np.mean(hybrid)),
                                "diff_vs_all_msa": float(np.mean(hybrid) - base.mean())}
        summary["triage_soloseq_plddt_then_msa"] = policy
    figures.fig_adapter(by, groups["all181"], adapter, mlp, fig_dir)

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

    write_json(results / "summary.json", summary)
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
