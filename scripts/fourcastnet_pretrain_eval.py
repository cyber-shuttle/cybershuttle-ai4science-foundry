"""Score the pretrained runs on the test year: 5-day rollouts, lat-weighted RMSE and ACC vs 1.5° ERA5, persistence baseline. Usage: python fourcastnet_pretrain_eval.py RUN_DIR... --out DIR"""
import argparse
import csv
import json
import os

import matplotlib
import numpy as np
import torch

from fourcastnet_pretrain import AMP, build_model, load_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARS = {"z500": 14, "t850": 5}
NSTEPS = 20
INIT_EVERY = 36  # 9 days, as in the paper
LEADS = (24, 72, 120)


def lat_weights():
    lat = 90 - 1.5 * np.arange(120)
    w = np.cos(np.deg2rad(lat))
    return torch.tensor(w / w.mean(), dtype=torch.float32)[:, None]


def scores(pred, truth, clim, w):
    """pred/truth: (init, lead, H, W) in physical units -> RMSE and ACC per lead, averaged over inits."""
    rmse = ((w * (pred - truth) ** 2).mean((-2, -1))).sqrt().mean(0)
    pa, ta = pred - clim, truth - clim
    acc = (w * pa * ta).sum((-2, -1)) / ((w * pa ** 2).sum((-2, -1)) * (w * ta ** 2).sum((-2, -1))).sqrt()
    return rmse.cpu().numpy(), acc.mean(0).cpu().numpy()


@torch.no_grad()
def rollout(model, x0, nsteps):
    out, x = [x0], x0
    for _ in range(nsteps):
        x = model(x)
        out.append(x)
    return torch.stack(out, 1)  # (init, lead, 20, H, W)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--ckpt", default="best_ckpt.pt")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = "cuda"
    pretrain_dir = os.environ["PRETRAIN_DIR"]
    means, stds, time_means = load_stats(pretrain_dir)
    test = np.load(os.path.join(pretrain_dir, "data", f"{os.environ['PRETRAIN_TEST_YEAR']}.npy"), mmap_mode="r")
    inits = np.arange(0, len(test) - NSTEPS, INIT_EVERY)
    truth = torch.from_numpy(np.stack([test[i:i + NSTEPS + 1] for i in inits])).to(dev)  # (init, lead, 20, H, W)
    m, s = (torch.from_numpy(a).to(dev) for a in (means, stds))
    clim = torch.from_numpy(time_means).to(dev)
    w = lat_weights().to(dev)
    hours = 6 * np.arange(NSTEPS + 1)
    print(f"test year {os.environ['PRETRAIN_TEST_YEAR']}: {len(inits)} start dates, every {INIT_EVERY // 4} days")

    results = {"persistence": {"years": None}}
    for var, c in VARS.items():
        pers = truth[:, :1, c].expand(-1, NSTEPS + 1, -1, -1)
        results["persistence"][var] = scores(pers, truth[:, :, c], clim[:, c], w)

    for run in args.runs:
        ckpt = torch.load(os.path.join(run, args.ckpt), map_location=dev, weights_only=False)  # our own checkpoints
        cfg = ckpt["config"]
        model = build_model(cfg["patch"]).to(dev).eval()
        model.load_state_dict(ckpt["model_state"])
        x0 = (truth[:, 0] - m[0]) / s[0]
        with torch.autocast("cuda", dtype=AMP):
            pred = rollout(model, x0, NSTEPS).float() * s[0] + m[0]
        name = f"{cfg['years']}y-{cfg['steps'] // 1000}k"  # data size and step budget
        results[name] = {"years": cfg["years"], "steps": cfg["steps"], "step": ckpt["step"], "epochs": cfg["epochs"]}
        for var, c in VARS.items():
            results[name][var] = scores(pred[:, :, c], truth[:, :, c], clim[:, c], w)
        results[name]["finite"] = bool(torch.isfinite(pred).all())
        print(f"{name}: checkpoint step {ckpt['step']}, {cfg['epochs']:.1f} epochs, finite {results[name]['finite']}")
        del pred

    idx = [int(np.where(hours == h)[0][0]) for h in LEADS]
    lines = [f"Test year {os.environ['PRETRAIN_TEST_YEAR']}, {len(inits)} start dates, 1.5° grid, lat-weighted RMSE / ACC", ""]
    header = f"{'model':12s}" + "".join(f"{var + ' ' + str(h) + 'h':>16s}" for var in VARS for h in LEADS)
    lines.append(header)
    order = ["persistence"] + sorted((n for n in results if n != "persistence"), key=lambda n: (results[n]["steps"], results[n]["years"]))
    for name in order:
        r = results[name]
        lines.append(f"{name:12s}" + "".join(f"{r[var][0][i]:9.2f} {r[var][1][i]:5.3f}" + " " for var in VARS for i in idx))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "results.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({n: {k: (v[0].tolist(), v[1].tolist()) if k in VARS else v for k, v in r.items()} | {"hours": hours.tolist()} for n, r in results.items()}, f, indent=1)

    runs = order[1:]
    budgets = sorted({results[n]["steps"] for n in runs})
    fig, axes = plt.subplots(1, len(VARS), figsize=(11, 4))
    for ax, var in zip(axes, VARS):
        for n in runs:
            ax.plot(hours, results[n][var][0], "o-", ms=3, label=n)
        ax.plot(hours, results["persistence"][var][0], "k--", label="persistence")
        ax.set(title=f"{var} RMSE vs lead time", xlabel="lead time (h)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "rmse_vs_lead.png"), dpi=120)

    fig, axes = plt.subplots(1, len(VARS), figsize=(11, 4))
    years = sorted({results[n]["years"] for n in runs})
    for ax, var in zip(axes, VARS):
        for h, i in zip(LEADS, idx):
            color = None
            for b, style in zip(budgets, ["o-", "s--", "^:"]):
                sel = [n for n in runs if results[n]["steps"] == b]
                line, = ax.plot([results[n]["years"] for n in sel], [results[n][var][0][i] for n in sel], style, color=color, label=f"{h} h, {b // 1000}k steps")
                color = line.get_color()
            ax.axhline(results["persistence"][var][0][i], color=color, ls=":", lw=1)
        ax.set(xscale="log", xticks=years, xticklabels=years, title=f"{var} RMSE vs training data (dotted: persistence)", xlabel="years of training data")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "rmse_vs_years.png"), dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    for run in args.runs:
        with open(os.path.join(run, "log.csv")) as f:
            rows = list(csv.DictReader(f))
        cfg = json.load(open(os.path.join(run, "config.json")))
        step = [int(r["step"]) for r in rows]
        line, = ax.plot(step, [float(r["train_loss"]) for r in rows], lw=1, label=f"{cfg['years']}y-{cfg['steps'] // 1000}k train")
        ax.plot(step, [float(r["valid_loss"]) for r in rows], "--", color=line.get_color(), label=f"{cfg['years']}y-{cfg['steps'] // 1000}k valid")
    ax.set(yscale="log", xlabel="step", ylabel="relative L2 loss", title="Training curves")
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "loss_curves.png"), dpi=120)


if __name__ == "__main__":
    main()
