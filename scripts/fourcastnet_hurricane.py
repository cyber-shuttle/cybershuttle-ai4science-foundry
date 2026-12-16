"""Track hurricanes in 5-day forecasts and score them against IBTrACS best tracks.
Sources: ERA5 at 0.25° and 1.5°, the v0 paper weights (0.25°) and our pretrained runs (1.5°).
Usage: python fourcastnet_hurricane.py V0_RUN_DIR [PRETRAIN_RUN_DIR...] --out DIR"""
import argparse
import csv
import json
import os
from datetime import datetime, timedelta

import h5py
import matplotlib
import numpy as np
import torch

from fourcastnet_pretrain import AMP, build_model, load_stats
from fourcastnet_pretrain_eval import rollout

matplotlib.use("Agg")
import matplotlib.pyplot as plt

U10, V10, MSL = 0, 1, 4  # channel indices
NSTEPS = 20
SEARCH_KM = 400  # how far from the first guess the center can be
WIND_KM = 300  # max wind is taken within this radius of the center
LEADS = (24, 48, 72, 96, 120)
PLOT = ["ERA5 0.25°", "v0 0.25°", "16y-40k", "1y-40k", "16y-10k"]  # sources drawn in the figures, besides IBTrACS
KT = 1.94384  # m/s to knots
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def grid(h, w):
    res = 360 / w
    return 90 - res * np.arange(h), res * np.arange(w)  # 90N first, longitude 0 to 360


def dist_km(lat0, lon0, lat, lon):
    """Great-circle distance; lat and lon broadcast."""
    p0, p = np.deg2rad(lat0), np.deg2rad(lat)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.deg2rad(lon - lon0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def track(fields, start):
    """Follow the sea-level pressure minimum from the IBTrACS position at lead 0.
    fields: (lead, 3, H, W) with u10, v10, msl. Returns (lead, 4): lat, lon, min pressure (hPa), max 10 m wind (kt)."""
    lat, lon = grid(*fields.shape[-2:])
    lat2, lon2 = lat[:, None], lon[None, :]
    out, guess, prev = [], start, None
    for f in fields:
        msl, wind = f[2], np.hypot(f[0], f[1])
        i, j = np.unravel_index(np.where(dist_km(*guess, lat2, lon2) < SEARCH_KM, msl, np.inf).argmin(), msl.shape)
        pos = (lat[i], lon[j])
        near = dist_km(*pos, lat2, lon2) < WIND_KM
        out.append((pos[0], pos[1], msl[i, j] / 100, wind[near].max() * KT))
        # first guess for the next step: keep the last 6 h motion
        guess = pos if prev is None else (2 * pos[0] - prev[0], pos[1] + (pos[1] - prev[1] + 180) % 360 - 180)
        prev = pos
    return np.array(out)


def load_ibtracs(path, storms, year):
    """6-hourly best-track points: {storm: {time: (lat, lon 0-360, pressure hPa, wind kt)}}."""
    best = {s: {} for s in storms}
    with open(path) as f:
        rows = csv.DictReader(f)
        next(rows)  # units row
        for r in rows:
            t = datetime.fromisoformat(r["ISO_TIME"])
            if r["SEASON"] == str(year) and r["NAME"] in best and t.minute == 0 and t.hour % 6 == 0:
                num = lambda s: float(s) if s.strip() else np.nan
                best[r["NAME"]][t] = (float(r["LAT"]), float(r["LON"]) % 360, num(r["USA_PRES"]), num(r["USA_WIND"]))
    return best


def load_v0(run_dir, init, weights_dir):
    """NVlabs saves normalized fields; returns physical (forecast, truth), each (lead, 3, 720, 1440)."""
    stats = os.path.join(weights_dir, "stats_v0")
    m, s = (np.load(os.path.join(stats, f)).reshape(-1)[:5, None, None] for f in ("global_means.npy", "global_stds.npy"))
    with h5py.File(os.path.join(run_dir, init[:13], "autoregressive_predictions_z500_vis.h5"), "r") as f:
        pred, truth = (f[k][0, :, :5] * s + m for k in ("predicted", "ground_truth"))
    return pred[:, [U10, V10, MSL]], truth[:, [U10, V10, MSL]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("v0_run", help="fourcastnet_inference.py output for HURRICANE_INITS")
    p.add_argument("runs", nargs="*", help="pretrained run dirs")
    p.add_argument("--ckpt", default="best_ckpt.pt")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hdir, pdir = os.environ["HURRICANE_DIR"], os.environ["PRETRAIN_DIR"]
    year = int(os.environ["PRETRAIN_TEST_YEAR"])
    inits = os.environ["HURRICANE_INITS"].split()
    best = load_ibtracs(os.path.join(hdir, os.path.basename(os.environ["IBTRACS_URL"])), os.environ["HURRICANE_STORMS"].split(), year)
    test = np.load(os.path.join(pdir, "data", f"{year}.npy"), mmap_mode="r")
    means, stds, _ = load_stats(pdir)
    m, s = (torch.from_numpy(a).to(DEV) for a in (means, stds))

    models = {}
    for run in args.runs:
        ckpt = torch.load(os.path.join(run, args.ckpt), map_location=DEV, weights_only=False)  # our own checkpoints
        cfg = ckpt["config"]
        model = build_model(cfg["patch"]).to(DEV).eval()
        model.load_state_dict(ckpt["model_state"])
        models[f"{cfg['years']}y-{cfg['steps'] // 1000}k"] = model

    hours = 6 * np.arange(NSTEPS + 1)
    tracks = {}
    for init in inits:
        t0 = datetime.fromisoformat(init)
        times = [t0 + timedelta(hours=int(h)) for h in hours]
        storm = next(n for n, pts in best.items() if t0 in pts)
        obs = np.array([best[storm].get(t, (np.nan,) * 4) for t in times])
        start = tuple(obs[0, :2])

        v0_pred, v0_truth = load_v0(args.v0_run, init, os.environ["WEIGHTS_DIR"])
        i0 = int((t0 - datetime(year, 1, 1)).total_seconds() // 21600)
        coarse = torch.from_numpy(np.array(test[i0:i0 + NSTEPS + 1])).to(DEV)
        src = {"IBTrACS": obs, "ERA5 0.25°": track(v0_truth, start), "ERA5 1.5°": track(coarse[:, [U10, V10, MSL]].cpu().numpy(), start),
               "v0 0.25°": track(v0_pred, start), "no motion": np.repeat(obs[:1], len(hours), 0)}
        for name, model in models.items():
            with torch.no_grad(), torch.autocast(DEV, dtype=AMP, enabled=DEV == "cuda"):
                pred = rollout(model, ((coarse[:1] - m[0]) / s[0]), NSTEPS).float()[0] * s[0] + m[0]
            src[name] = track(pred[:, [U10, V10, MSL]].cpu().numpy(), start)
        src["no motion"][:, 2:] = np.nan
        tracks[init] = {"storm": storm, "hours": hours.tolist(), "sources": {k: v.tolist() for k, v in src.items()}}
        err0 = dist_km(*start, *src["ERA5 0.25°"][0, :2])
        print(f"{init} {storm}: ERA5 0.25° center {err0:.0f} km from IBTrACS at lead 0, finite {all(np.isfinite(v[:, :2]).all() for v in src.values())}")

    write_results(tracks, args.out)
    plot(tracks, args.out, os.path.join(hdir, "land_sea_mask.npy"))


def track_errors(tracks):
    """{source: (n_init, lead)} distance to IBTrACS in km."""
    err = {}
    for tr in tracks.values():
        obs = np.array(tr["sources"]["IBTrACS"])
        for name, v in tr["sources"].items():
            if name != "IBTrACS":
                v = np.array(v)
                err.setdefault(name, []).append(dist_km(obs[:, 0], obs[:, 1], v[:, 0], v[:, 1]))
    return {k: np.array(v) for k, v in err.items()}


def write_results(tracks, out):
    hours = np.array(next(iter(tracks.values()))["hours"])
    idx = [int(np.where(hours == h)[0][0]) for h in LEADS]
    err = track_errors(tracks)
    lines = [f"Track error vs IBTrACS (km), mean of {len(tracks)} start dates", "", f"{'source':12s}" + "".join(f"{h:>7d}h" for h in LEADS)]
    lines += [f"{n:12s}" + "".join(f"{np.nanmean(e[:, i]):8.0f}" for i in idx) for n, e in err.items()]
    names = [n for n in next(iter(tracks.values()))["sources"] if n != "no motion"]
    lines += ["", "Intensity over each 5-day forecast: lowest sea-level pressure (hPa) / highest 10 m wind (kt)", "",
              f"{'start':15s}{'storm':10s}" + "".join(f"{n:>14s}" for n in names)]
    for init, tr in tracks.items():
        row = [np.array(tr["sources"][n]) for n in names]
        lines.append(f"{init[:13]:15s}{tr['storm']:10s}" + "".join(f"{np.nanmin(v[:, 2]):8.0f} /{np.nanmax(v[:, 3]):4.0f}" for v in row))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "results.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out, "tracks.json"), "w") as f:
        json.dump(tracks, f, indent=1)


def panels(n, height):
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, height * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, axes.flat[:n]


def west(lon):
    return np.where(lon > 180, lon - 360, lon)


def plot(tracks, out, lsm_path):
    lsm = np.load(lsm_path) if os.path.exists(lsm_path) else None
    names = ["IBTrACS"] + [n for n in PLOT if n in next(iter(tracks.values()))["sources"]]
    style = {"IBTrACS": dict(color="k", lw=2.5), "ERA5 0.25°": dict(color="gray", ls="--"), "ERA5 1.5°": dict(color="gray", ls="-."),
             "no motion": dict(color="gray", ls=":"), "v0 0.25°": dict(color="C0"), "16y-40k": dict(color="C1"), "1y-40k": dict(color="C2"),
             "16y-10k": dict(color="C3")}

    fig, axes = panels(len(tracks), 4.5)
    for ax, (init, tr) in zip(axes, tracks.items()):
        obs = np.array(tr["sources"]["IBTrACS"])
        if lsm is not None:
            lat, lon = grid(*lsm.shape)
            order = np.argsort(west(lon))
            ax.contourf(west(lon)[order], lat, lsm[:, order], levels=[0.5, 1.5], colors=["#e8e4da"])
        for name in names:
            v = np.array(tr["sources"][name])
            ax.plot(west(v[:, 1]), v[:, 0], marker="o", ms=2, label=name, **style.get(name, {}))
        ax.set(xlim=(np.nanmin(west(obs[:, 1])) - 8, np.nanmax(west(obs[:, 1])) + 8), ylim=(np.nanmin(obs[:, 0]) - 8, np.nanmax(obs[:, 0]) + 8),
               title=f"{tr['storm'].title()}, start {init[:13]}", xlabel="longitude", ylabel="latitude")
        ax.set_aspect("equal")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tracks.png"), dpi=120)

    fig, axes = panels(len(tracks), 3.5)
    for ax, (init, tr) in zip(axes, tracks.items()):
        for name in names:
            ax.plot(tr["hours"], np.array(tr["sources"][name])[:, 2], marker="o", ms=2, label=name, **style.get(name, {}))
        ax.set(title=f"{tr['storm'].title()}, start {init[:13]}", xlabel="lead time (h)", ylabel="lowest sea-level pressure (hPa)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "intensity.png"), dpi=120)

    err = track_errors(tracks)
    fig, ax = plt.subplots(figsize=(6, 4))
    hours = next(iter(tracks.values()))["hours"]
    for name in names[1:] + ["ERA5 1.5°", "no motion"]:
        if name in err:
            ax.plot(hours, np.nanmean(err[name], 0), marker="o", ms=3, label=name, **style.get(name, {}))
    ax.set(xlabel="lead time (h)", ylabel="track error vs IBTrACS (km)", title=f"Mean track error, {len(tracks)} start dates")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "track_error.png"), dpi=120)


if __name__ == "__main__":
    main()
