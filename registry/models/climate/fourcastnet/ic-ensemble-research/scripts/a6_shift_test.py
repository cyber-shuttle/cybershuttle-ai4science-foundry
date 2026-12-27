#!/usr/bin/env python3
"""E4: does the channel 15 statistics mismatch change the Z500 forecast?

E3 found that the released global mean for channel 15 (t500 in the paper's channel order)
is far from the average of that channel in the bundled 2018 file. Upstream standardizes every
input with (x - means) / stds, so that channel enters the model several standard deviations
away from zero in every input state. This script moves the mean used for channel 15 a fraction
f of the way from the released value to the evaluation window's value, reruns the start-0
rollout for each f, and reports Z500 and T850 ACC. f = 0 is the unchanged control, f = 1
centers channel 15 on the window.

Upstream code is untouched. The only change is params.means[15], set between runs and restored
at the end. Nothing is retrained, so this probes how sensitive the released weights are to the
channel 15 offset. It does not show which of the two files is "right".

Usage (inside the Slurm job in slurm/run_a6_shift.sbatch):
    python scripts/a6_shift_test.py --fourcastnet-repo ~/FourCastNet --weights <backbone.ckpt> \
        --out-dir <dir> --reference outputs_a6/multi_ic.npz --paper-csv reference/paper_z500_acc_approx.csv
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ens_stats as es  # noqa: E402

CHANNELS = {"z500": 14, "t850": 5}
TABLE_LEADS = [96, 144, 192, 234]
STEP_HOURS = 6


def window_mean_of(data, ch, H=720):
    """Latitude-weighted mean of channel `ch` over every state in the file (same weights as E3)."""
    w = es.lat_weights(H)
    x = np.asarray(data[:, ch, 0:H, :], dtype=np.float64)
    return float(np.sum(w[None, :, None] * x) / (w.sum() * x.shape[0] * x.shape[2]))


def run_shift(params, setup_fn, infer_fn, ch, fractions, ic=0, H=720, log=print):
    """Rerun the start-`ic` rollout once per fraction. Returns a dict of arrays for np.savez."""
    data, model = setup_fn(params)
    params["perturb"] = False
    params["log_to_screen"] = False
    n_states = len(data)
    params["prediction_length"] = n_states - ic
    released = float(np.asarray(params.means[ch]).reshape(-1)[0])
    wmean = window_mean_of(data, ch, H)
    acc, rmse, secs = [], [], []
    try:
        for f in fractions:
            params.means[ch] = released + f * (wmean - released)
            t0 = time.time()
            out = infer_fn(params, ic, data, model)
            secs.append(time.time() - t0)
            rmse.append(np.asarray(out[2][0]))
            acc.append(np.asarray(out[3][0]))
            log(f"f={f:+.2f} mean used={float(np.asarray(params.means[ch]).reshape(-1)[0]):.2f} "
                f"{secs[-1]:.1f}s Z500 ACC@last={acc[-1][-1, CHANNELS['z500']]:.4f}")
    finally:
        params.means[ch] = released
    gstd = float(np.asarray(params.stds[ch]).reshape(-1)[0])
    return {"fractions": np.array(fractions, dtype=float), "channel": np.array(ch),
            "released_mean": np.array(released), "window_mean": np.array(wmean),
            "channel_std": np.array(gstd), "ic_index": np.array(ic),
            "lead_hours": np.arange(acc[0].shape[0]) * STEP_HOURS,
            "acc": np.stack(acc), "rmse": np.stack(rmse), "seconds": np.array(secs),
            "synthetic": np.array(False)}


def summarize(res, paper=None, reference_diff=None):
    """Markdown lines for a6_shift_summary.md."""
    lead = res["lead_hours"]
    f = res["fractions"]
    rel, win, sd = float(res["released_mean"]), float(res["window_mean"]), float(res["channel_std"])
    L = ["# E4. Channel 15 mean re-normalization, start 0", "",
         f"Released mean {rel:.2f}, window mean {win:.2f}, std {sd:.2f}, so f = 1 moves the "
         f"normalized input of channel 15 from {(win - rel) / sd:+.2f} to 0 standard deviations. "
         "f = 0 is the unchanged control.", ""]
    if reference_diff is not None:
        L += [f"Control check: f = 0 against start 0 of the Assignment 6 multi-start run, "
              f"max abs ACC difference over all channels and leads = {reference_diff:.2e}.", ""]
    for name, ch in CHANNELS.items():
        hdr = "| f | normalized ch15 input | " + " | ".join(f"{lh} h" for lh in TABLE_LEADS if lh in lead) + " |"
        L += [f"{name.upper()} ACC" + (" (paper approx: " + ", ".join(
              f"{lh} h {paper[lh]}" for lh in TABLE_LEADS if lh in paper) + ")" if paper and name == "z500" else ""),
              "", hdr, "|---|---|" + "---|" * len([lh for lh in TABLE_LEADS if lh in lead])]
        for k, fk in enumerate(f):
            cells = []
            for lh in TABLE_LEADS:
                if lh in lead:
                    cells.append(f"{res['acc'][k, int(np.where(lead == lh)[0][0]), ch]:.3f}")
            L.append(f"| {fk:+.2f} | {(win - (rel + fk * (win - rel))) / sd:+.2f} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fourcastnet-repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--channel", type=int, default=15)
    ap.add_argument("--fractions", default="-0.5,0,0.5,1,1.5")
    ap.add_argument("--reference", default=None, help="multi_ic.npz from the Assignment 6 multi-start run")
    ap.add_argument("--paper-csv", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fractions = [float(x) for x in args.fractions.split(",")]

    import torch
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    import ensemble_inference as ei
    inf, params = ei.build_params(args)

    t0 = time.time()
    res = run_shift(params, inf.setup, inf.autoregressive_inference, args.channel, fractions,
                    log=lambda s: print(s, flush=True))
    paper = None
    if args.paper_csv and os.path.isfile(args.paper_csv):
        paper = {int(r["lead_hours"]): float(r["z500_acc_approx"]) for r in csv.DictReader(open(args.paper_csv))}
    ref_diff = None
    if args.reference and os.path.isfile(args.reference) and 0.0 in fractions:
        ref = np.load(args.reference)["acc"][0]
        k0 = fractions.index(0.0)
        T = min(ref.shape[0], res["acc"].shape[1])
        ref_diff = float(np.nanmax(np.abs(ref[:T] - res["acc"][k0][:T])))
        print(f"control check vs multi_ic start 0: max |dACC| = {ref_diff:.2e}", flush=True)

    L = summarize(res, paper, ref_diff)
    np.savez_compressed(os.path.join(args.out_dir, "a6_shift.npz"), **res)
    with open(os.path.join(args.out_dir, "a6_shift_summary.md"), "w") as fh:
        fh.write("\n".join(L))
    meta = {"torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "total_seconds": time.time() - t0, "fractions": fractions, "channel": args.channel}
    with open(os.path.join(args.out_dir, "a6_shift.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lead = res["lead_hours"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (name, ch) in zip(axs, CHANNELS.items()):
        for k, fk in enumerate(fractions):
            ax.plot(lead, res["acc"][k, :, ch], lw=2 if fk == 0 else 1.3, ls="-" if fk == 0 else "--",
                    label=f"f = {fk:+.1f}" + (" (control)" if fk == 0 else ""))
        if paper and name == "z500":
            ax.plot(list(paper), list(paper.values()), "o", color="C3", label="paper (approx)")
        ax.set_title(f"{name.upper()} start 0: channel {args.channel} mean shifted by f", fontsize=10)
        ax.set_xlabel("lead (h)"); ax.set_ylabel("ACC"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "a6_shift.png"), dpi=150); plt.close(fig)
    print("\n".join(L))
    print(f"\nWrote a6_shift.npz, a6_shift_summary.md, a6_shift.json, a6_shift.png to {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
