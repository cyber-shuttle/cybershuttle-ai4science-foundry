#!/usr/bin/env python3
"""Summarize and plot the FourCastNet IC-perturbation ensemble results.

    python scripts/analyze_ensemble.py --results-dir outputs \
        --control-csv reference/z500_skill_6205007.csv \
        --paper-csv reference/paper_z500_acc_approx.csv

Reads outputs/ensemble_L*_N*.npz written by scripts/ensemble_inference.py and writes
  outputs/ens_z500_acc_members.png, ens_z500_spread_skill.png,
  outputs/ens_t850_acc_members.png, ens_t850_spread_skill.png,
  outputs/ensemble_summary.md, outputs/ensemble_summary.csv
and prints the control-vs-reference check and the key numbers.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Z500, T850 = 14, 5
CHAN = {"z500": Z500, "t850": T850}
TABLE_LEADS = [24, 72, 120, 168, 192, 234]


def load_runs(results_dir, allow_synthetic):
    runs = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "ensemble_L*_N*.npz"))):
        d = dict(np.load(p, allow_pickle=False))
        if bool(d["synthetic"]) and not allow_synthetic:
            sys.exit(f"{p} is marked synthetic. Refusing to analyze it as real evidence "
                     "(use --allow-synthetic only for testing the script).")
        runs[float(d["level"])] = d
    if not runs:
        sys.exit(f"No ensemble_L*_N*.npz files in {results_dir}")
    return runs


def read_csv_cols(path, *cols):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return [np.array([float(r[c]) for r in rows]) for c in cols]


def idx(lead_hours, lead):
    return int(np.where(lead_hours == lead)[0][0])


def stamp(ax, synthetic):
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC TEST DATA", transform=ax.transAxes, ha="center", va="center",
                fontsize=22, color="red", alpha=0.35, rotation=20)


def plot_members(runs, control, paper, var, out, synthetic):
    ch = CHAN[var]
    levels = sorted(l for l in runs if l > 0)
    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, lev in zip(axes, levels):
        d = runs[lev]
        lead = d["lead_hours"]
        for k in range(d["member_acc"].shape[0]):
            ax.plot(lead, d["member_acc"][k, :, ch], color="tab:blue", alpha=0.25, lw=0.8)
        ax.plot(lead, d[f"{var}_ens_mean_acc"], color="tab:blue", lw=2, label="ensemble mean")
        if control is not None:
            c = control["member_acc"][0, :, ch]
            ax.plot(control["lead_hours"], c, "k--", lw=1.5, label="control (no noise)")
        if paper is not None and var == "z500":
            ax.plot(paper[0], paper[1], "o", color="tab:red", ms=5, label="paper, approx (by eye)")
        ax.axhline(0.6, color="gray", lw=0.8, ls=":")
        ax.set_title(f"noise {lev:g} sigma, N={d['member_acc'].shape[0]}", fontsize=10)
        ax.set_xlabel("lead time (h)")
        stamp(ax, synthetic)
    axes[0].set_ylabel(f"{var.upper()} ACC")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_spread_skill(runs, var, out, synthetic):
    levels = sorted(l for l in runs if l > 0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    cmap = plt.get_cmap("viridis")
    for i, lev in enumerate(levels):
        d = runs[lev]
        col = cmap(i / max(1, len(levels) - 1))
        lead = d["lead_hours"]
        a1.plot(lead, d[f"{var}_ens_mean_rmse"], color=col, lw=2, label=f"RMSE of mean, {lev:g}")
        a1.plot(lead, d[f"{var}_spread"], color=col, lw=2, ls="--")
        a2.plot(lead, d[f"{var}_spread_skill_adj"], color=col, lw=2, label=f"{lev:g} sigma")
    a1.set_xlabel("lead time (h)")
    a1.set_ylabel(f"{var.upper()} (physical units)")
    a1.set_title("solid: ensemble-mean RMSE, dashed: spread", fontsize=10)
    a1.legend(fontsize=7)
    a2.axhline(1.0, color="k", lw=1, ls=":")
    a2.set_xlabel("lead time (h)")
    a2.set_ylabel("finite-size-adjusted spread / RMSE")
    a2.set_title("1 = reliable, below 1 = underdispersive", fontsize=10)
    a2.legend(fontsize=7)
    stamp(a1, synthetic)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def control_check(control, ref_csv, acc_tol=0.01, rmse_tol=10.0):
    lead, acc, rmse = read_csv_cols(ref_csv, "lead_hours", "z500_acc", "z500_rmse")
    n = min(len(lead), control["member_acc"].shape[1])
    a = control["member_acc"][0, :n, Z500]
    r = control["member_rmse"][0, :n, Z500]
    da, dr = float(np.max(np.abs(a - acc[:n]))), float(np.max(np.abs(r - rmse[:n])))
    ok = da <= acc_tol and dr <= rmse_tol
    return ok, da, dr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="outputs")
    ap.add_argument("--control-csv", default="reference/z500_skill_6205007.csv")
    ap.add_argument("--paper-csv", default="reference/paper_z500_acc_approx.csv")
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()

    runs = load_runs(args.results_dir, args.allow_synthetic)
    synthetic = any(bool(d["synthetic"]) for d in runs.values())
    control = runs.get(0.0)
    paper = None
    if os.path.isfile(args.paper_csv):
        paper = read_csv_cols(args.paper_csv, "lead_hours", "z500_acc_approx")

    lines = ["# Ensemble summary", ""]
    if synthetic:
        lines += ["**SYNTHETIC TEST DATA. Not experimental evidence.**", ""]

    if control is not None and os.path.isfile(args.control_csv):
        ok, da, dr = control_check(control, args.control_csv)
        msg = (f"Control vs job 6205007 (Z500): max |dACC|={da:.2e}, max |dRMSE|={dr:.2e} "
               f"-> {'PASS' if ok else 'FAIL'} (tolerances 0.01 and 10, same as validate.py)")
        print(msg)
        lines += [msg, ""]
    elif control is None:
        lines += ["No control run (level 0) found.", ""]

    d0 = runs[min(runs)]
    for var in CHAN:
        for kind in ("rmse", "acc"):
            k = f"xcheck_max_abs_diff_{kind}_{var}"
            if k in d0:
                lines.append(f"Internal cross-check {var} {kind}: max abs diff vs upstream = {float(d0[k]):.2e}")
    lines.append("")

    csv_rows = [["var", "noise_level", "N", "lead_hours", "member_min", "member_median",
                 "member_max", "control", "ens_mean_acc", "ens_mean_rmse", "spread",
                 "spread_skill_adj"]]
    for var, ch in CHAN.items():
        lines += [f"## {var.upper()} ACC across members, and spread/skill", "",
                  "| noise (sigma) | N | lead (h) | member ACC min / median / max | control ACC | "
                  "ens-mean RMSE | spread | adj. spread/RMSE |", "|---|---|---|---|---|---|---|---|"]
        for lev in sorted(l for l in runs if l > 0):
            d = runs[lev]
            n = d["member_acc"].shape[0]
            for lead in TABLE_LEADS:
                if lead not in d["lead_hours"]:
                    continue
                i = idx(d["lead_hours"], lead)
                a = d["member_acc"][:, i, ch]
                c = control["member_acc"][0, i, ch] if control is not None else float("nan")
                lines.append(
                    f"| {lev:g} | {n} | {lead} | {a.min():.3f} / {np.median(a):.3f} / {a.max():.3f} | "
                    f"{c:.3f} | {d[f'{var}_ens_mean_rmse'][i]:.1f} | {d[f'{var}_spread'][i]:.1f} | "
                    f"{d[f'{var}_spread_skill_adj'][i]:.2f} |")
                csv_rows.append([var, lev, n, lead, a.min(), np.median(a), a.max(), c,
                                 d[f"{var}_ens_mean_acc"][i], d[f"{var}_ens_mean_rmse"][i],
                                 d[f"{var}_spread"][i], d[f"{var}_spread_skill_adj"][i]])
        lines.append("")

    if paper is not None:
        lines += ["## Is the paper's approximate Z500 ACC inside the member range?", "",
                  "| noise (sigma) | lead (h) | paper (approx) | member min | member max | inside? |",
                  "|---|---|---|---|---|---|"]
        for lev in sorted(l for l in runs if l > 0):
            d = runs[lev]
            for lead, pv in zip(paper[0], paper[1]):
                if lead in d["lead_hours"]:
                    a = d["member_acc"][:, idx(d["lead_hours"], int(lead)), Z500]
                    lines.append(f"| {lev:g} | {int(lead)} | {pv:.2f} | {a.min():.3f} | {a.max():.3f} | "
                                 f"{'yes' if a.min() <= pv <= a.max() else 'no'} |")
        lines.append("")

    odir = args.results_dir
    for var in CHAN:
        plot_members(runs, control, paper, var, os.path.join(odir, f"ens_{var}_acc_members.png"), synthetic)
        plot_spread_skill(runs, var, os.path.join(odir, f"ens_{var}_spread_skill.png"), synthetic)
    with open(os.path.join(odir, "ensemble_summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(odir, "ensemble_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    print("\n".join(lines))
    print(f"\nWrote figures, ensemble_summary.md and ensemble_summary.csv to {odir}/")


if __name__ == "__main__":
    main()
