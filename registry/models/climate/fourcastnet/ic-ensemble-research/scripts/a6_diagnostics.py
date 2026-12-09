#!/usr/bin/env python3
"""Assignment 6 diagnostics for the FourCastNet 192 h Z500 ACC gap.

    python scripts/a6_diagnostics.py --results-dir outputs_a6 \
        --paper-csv reference/paper_z500_acc_approx.csv --out-dir outputs_a6

Reads multi_ic.npz, ic0_fields.npz and paths.json (from multi_ic_inference.py) and the
bundled ERA5 h5 file, and writes figures and a6_summary.md / a6_summary.csv.

Three checks:
  E1  Start-time sensitivity: Z500 and T850 ACC from every usable initial state.
  E2  ACC definition: the same predicted and true fields scored with four anomaly
      definitions, plus a persistence forecast as a reference.
  E3  Statistics pairing: window mean and std of each of the 20 channels against the
      released global_means.npy and global_stds.npy.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ens_stats as es  # noqa: E402
import a6_stats as a6  # noqa: E402

CH = {"z500": 14, "t850": 5}
# FourCastNet paper table order; indices 5 and 14 match upstream's T850 and Z500.
NAMES = ["u10", "v10", "t2m", "sp", "msl", "t850", "u1000", "v1000", "z1000", "u850",
         "v850", "z850", "u500", "v500", "z500", "t500", "z50", "r500", "r850", "tcwv"]
TABLE_LEADS = [96, 144, 192, 234]


def read_paper(path):
    if not os.path.isfile(path):
        return None
    rows = list(csv.DictReader(open(path)))
    return {int(r["lead_hours"]): float(r["z500_acc_approx"]) for r in rows}


def load_truth(h5path, channels, H=720):
    import h5py
    with h5py.File(h5path, "r") as f:
        d = f["fields"]
        return {c: np.asarray(d[:, c, 0:H, :], dtype=np.float64) for c in channels}


def window_stats(h5path, gmean, gstd, w, H=720):
    import h5py
    rows = []
    with h5py.File(h5path, "r") as f:
        d = f["fields"]
        for c in range(20):
            x = np.asarray(d[:, c, 0:H, :], dtype=np.float64)
            mean = float(np.sum(w[None, :, None] * x) / (w.sum() * x.shape[0] * x.shape[2]))
            var = float(np.sum(w[None, :, None] * (x - mean) ** 2) / (w.sum() * x.shape[0] * x.shape[2]))
            z, ratio = a6.window_check(mean, np.sqrt(var), float(gmean[c]), float(gstd[c]))
            rows.append((c, NAMES[c], mean, float(gmean[c]), float(gstd[c]), z, ratio))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--paper-csv", default="reference/paper_z500_acc_approx.csv")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--h5", default=None, help="override the h5 path from paths.json")
    args = ap.parse_args()
    out = args.out_dir or args.results_dir
    os.makedirs(out, exist_ok=True)

    m = dict(np.load(os.path.join(args.results_dir, "multi_ic.npz")))
    if bool(m["synthetic"]) and not args.allow_synthetic:
        sys.exit("multi_ic.npz is marked synthetic; refusing (use --allow-synthetic to test the script).")
    fields = dict(np.load(os.path.join(args.results_dir, "ic0_fields.npz")))
    paths = json.load(open(os.path.join(args.results_dir, "paths.json")))
    h5path = args.h5 or sorted(glob.glob(os.path.join(paths["inf_data_path"], "*.h5")))[0]
    paper = read_paper(args.paper_csv)
    lead = m["lead_hours"]
    ics = m["ics"]
    H = fields["z500_pred"].shape[1]
    w = es.lat_weights(H)
    tmeans = np.load(paths["time_means_path"])[0]
    gmean = np.load(paths["global_means_path"])[0, :, 0, 0]
    gstd = np.load(paths["global_stds_path"])[0, :, 0, 0]

    synth = bool(m["synthetic"])
    tag = " (SYNTHETIC TEST DATA)" if synth else ""
    L = ["# Assignment 6 diagnostics" + tag, ""]

    # ---------------- E1: start-time sensitivity
    L += ["## E1. Z500 ACC from every usable initial state", "",
          "Starts are 6 h apart, so they overlap heavily and are not independent samples. "
          "N is the number of starts long enough to reach that lead.", "",
          "| lead (h) | N starts | min | mean | max | start 0 | paper (approx) | persistence mean |",
          "|---|---|---|---|---|---|---|---|"]
    truth = load_truth(h5path, list(CH.values()), H)
    csv_rows = [["exp", "var", "lead_hours", "n", "min", "mean", "max", "start0", "paper", "persistence_mean"]]
    pers = {}
    for name, ch in CH.items():
        clim = (tmeans[ch][0:H] - gmean[ch]) / gstd[ch]
        tn = (truth[ch] - gmean[ch]) / gstd[ch]
        pers[name] = [a6.persistence_acc(tn, ic, clim, w) for ic in ics]
    for name, ch in CH.items():
        if name == "t850":
            L += ["", "T850 (same columns, no paper reference)", "",
                  "| lead (h) | N starts | min | mean | max | start 0 | persistence mean |", "|---|---|---|---|---|---|---|"]
        for lh in TABLE_LEADS:
            if lh not in lead:
                continue
            i = int(np.where(lead == lh)[0][0])
            vals = m["acc"][:, i, ch]
            ok = ~np.isnan(vals)
            if not ok.any():
                continue
            v = vals[ok]
            pv = np.mean([pers[name][k][i] for k in range(len(ics)) if ok[k]])
            p = paper.get(lh) if (paper and name == "z500") else None
            if name == "z500":
                L.append(f"| {lh} | {ok.sum()} | {v.min():.3f} | {v.mean():.3f} | {v.max():.3f} | "
                         f"{vals[0]:.3f} | {p if p is not None else ''} | {pv:.3f} |")
            else:
                L.append(f"| {lh} | {ok.sum()} | {v.min():.3f} | {v.mean():.3f} | {v.max():.3f} | "
                         f"{vals[0]:.3f} | {pv:.3f} |")
            csv_rows.append(["E1", name, lh, int(ok.sum()), v.min(), v.mean(), v.max(), vals[0], p, pv])
    L.append("")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (name, ch) in zip(axs, CH.items()):
        for k in range(len(ics)):
            T = len(lead) - ics[k]
            ax.plot(lead[:T], m["acc"][k, :T, ch], color="C0", alpha=0.25, lw=0.8)
        mean = np.nanmean(m["acc"][:, :, ch], axis=0)
        cnt = np.sum(~np.isnan(m["acc"][:, :, ch]), axis=0)
        ax.plot(lead[cnt >= 4], mean[cnt >= 4], color="C0", lw=2.2, label="mean over starts (N>=4)")
        ax.plot(lead, m["acc"][0, :, ch], color="k", ls="--", lw=1.6, label="start 0 (2018-01-01 00 UTC)")
        if paper and name == "z500":
            ax.plot(list(paper), list(paper.values()), "o", color="C3", label="paper (approx)")
        ax.set_title(f"{name.upper()} ACC by initial state" + tag, fontsize=10)
        ax.set_xlabel("lead (h)"); ax.set_ylabel("ACC"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "a6_acc_by_start.png"), dpi=150); plt.close(fig)

    # ---------------- E2: ACC definition ablation (start 0)
    L += ["## E2. Same start-0 forecast, four ACC definitions", "",
          "| var | lead (h) | upstream | unweighted | centered | window-mean clim | persistence |",
          "|---|---|---|---|---|---|---|"]
    checks = []
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (name, ch) in zip(axs, CH.items()):
        clim = (tmeans[ch][0:H] - gmean[ch]) / gstd[ch]
        var = a6.acc_variants(fields[f"{name}_pred"].astype(np.float64),
                              fields[f"{name}_truth"].astype(np.float64), clim, w)
        base = m["acc"][0, :, ch]
        diff = np.nanmax(np.abs(var["upstream"] - base))
        checks.append(f"- Check, {name}: recomputed upstream ACC vs the value inference.py wrote, "
                      f"max abs diff = {diff:.2e}")
        pe = pers[name][0]
        for lh in TABLE_LEADS:
            if lh not in lead:
                continue
            i = int(np.where(lead == lh)[0][0])
            L.append(f"| {name} | {lh} | {var['upstream'][i]:.3f} | {var['unweighted'][i]:.3f} | "
                     f"{var['centered'][i]:.3f} | {var['window_mean'][i]:.3f} | {pe[i]:.3f} |")
            csv_rows.append(["E2", name, lh, 1, var["upstream"][i], var["unweighted"][i],
                             var["centered"][i], var["window_mean"][i], None, pe[i]])
        for key, st in (("upstream", "-"), ("unweighted", "--"), ("centered", ":"), ("window_mean", "-.")):
            ax.plot(lead, var[key], st, label=key)
        ax.plot(lead, pe, color="gray", lw=1.5, label="persistence (upstream ACC)")
        if paper and name == "z500":
            ax.plot(list(paper), list(paper.values()), "o", color="C3", label="paper (approx)")
        ax.set_title(f"{name.upper()} start 0: ACC definition" + tag, fontsize=10)
        ax.set_xlabel("lead (h)"); ax.set_ylabel("ACC"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "a6_acc_definitions.png"), dpi=150); plt.close(fig)
    L += [""] + checks + [""]

    # ---------------- E3: statistics pairing
    L += ["## E3. Window statistics against the released normalization statistics", "",
          "z = (window mean - global mean) / global std. ratio = window std / global std. "
          "Matched statistics give small |z| and a ratio near 1. Flagged when |z| > 3 or the "
          "ratio is outside 0.3 to 3. Channel names follow the paper's table order.", "",
          "| ch | name | window mean | global mean | global std | z | ratio | flag |",
          "|---|---|---|---|---|---|---|---|"]
    flagged = 0
    flagged_ch = []
    for c, nm, mean, gm, gs, z, r in window_stats(h5path, gmean, gstd, w, H):
        fl = "FLAG" if (abs(z) > 3 or not (0.3 <= r <= 3)) else ""
        flagged += bool(fl)
        if fl:
            flagged_ch.append((c, nm))
        L.append(f"| {c} | {nm} | {mean:.4g} | {gm:.4g} | {gs:.4g} | {z:.2f} | {r:.2f} | {fl} |")
        csv_rows.append(["E3", nm, c, None, mean, gm, gs, z, r, fl])
    L += ["", f"Channels flagged: {flagged} of 20.", ""]
    if flagged_ch:
        L += ["### ACC of the flagged channels from the same forecasts", "",
              "The upstream ACC is uncentered. When a channel's data sit several standard deviations "
              "from the climatology file, both anomalies share a large constant and ACC approaches 1 "
              "whatever the forecast does. Read this table as a symptom of that offset. It is not a "
              "skill score for the channel.", "",
              "| channel | lead (h) | start 0 | mean over starts | N starts |", "|---|---|---|---|---|"]
        for c, nm in flagged_ch:
            for lh in TABLE_LEADS:
                if lh not in lead:
                    continue
                i = int(np.where(lead == lh)[0][0])
                vals = m["acc"][:, i, c]
                ok = ~np.isnan(vals)
                if ok.any():
                    L.append(f"| {nm} | {lh} | {vals[0]:.3f} | {vals[ok].mean():.3f} | {int(ok.sum())} |")
                    csv_rows.append(["E3acc", nm, lh, int(ok.sum()), None, vals[ok].mean(), None, vals[0], None, None])
        L.append("")

    with open(os.path.join(out, "a6_summary.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "a6_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    print("\n".join(L))
    print(f"\nWrote a6_summary.md, a6_summary.csv, a6_acc_by_start.png, a6_acc_definitions.png to {out}/")


if __name__ == "__main__":
    main()
