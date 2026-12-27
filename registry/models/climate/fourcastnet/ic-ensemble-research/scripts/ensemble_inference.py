#!/usr/bin/env python3
"""Seeded initial-condition-perturbation ensemble for FourCastNet (AFNO backbone).

Reuses NVlabs/FourCastNet inference/inference.py unchanged: it is imported from
its file path, and its own setup(), autoregressive_inference() and
gaussian_perturb() do the work. This script adds only
  1. a loop over members with a fixed seed per member (upstream draws unseeded noise),
  2. online ensemble statistics for Z500 and T850, so the ~3.3 GB per-member
     prediction arrays are never written to disk,
  3. a cross-check of those statistics against upstream's own RMSE/ACC.

Noise is added by upstream gaussian_perturb to the z-score normalized initial
state of all 20 channels, with std equal to --level in units of each channel's
standard deviation. --level 0 reproduces the unperturbed run.

Usage (inside a Slurm job, see slurm/run_ensemble.sbatch):
    python scripts/ensemble_inference.py \
        --fourcastnet-repo ~/FourCastNet --weights <backbone.ckpt> \
        --level 0.05 --members 20 --out-dir <dir>
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ens_stats as es  # noqa: E402

CHANNELS = {"z500": 14, "t850": 5}  # same indices as upstream `idxes`
STEP_HOURS = 6


def run_ensemble(params, setup_fn, infer_fn, seed_fn, level, members, seed0, ic,
                 log=print):
    """Run `members` rollouts and return a dict of arrays ready for np.savez.

    setup_fn(params) -> (data, model); infer_fn(params, ic, data, model) -> upstream tuple;
    seed_fn(int) seeds the RNG that gaussian_perturb draws from.
    """
    data, model = setup_fn(params)
    params["perturb"] = bool(level > 0)
    params["n_level"] = float(level)
    params["log_to_screen"] = False  # one log line per step per member is too noisy

    w = es.lat_weights(720)
    online = {}
    truth = {}
    clim = {}
    std = {}
    member_rmse, member_acc, member_secs = [], [], []
    xcheck = {}

    for m in range(members):
        seed_fn(seed0 + m)
        t0 = time.time()
        out = infer_fn(params, ic, data, model)
        seq_real, seq_pred = out[0][0], out[1][0]  # (T, C, H, W)
        rmse, acc = out[2][0], out[3][0]            # (T, C)
        member_secs.append(time.time() - t0)
        member_rmse.append(np.asarray(rmse))
        member_acc.append(np.asarray(acc))

        for name, ch in CHANNELS.items():
            pred_ch = np.asarray(seq_pred[:, ch])
            if name not in online:
                T, H, W = pred_ch.shape
                online[name] = es.OnlineEnsemble((T, H, W))
                truth[name] = np.asarray(seq_real[:, ch], dtype=np.float64)
                mu = np.asarray(params.means[ch], dtype=np.float64).reshape(-1)[0]
                sd = np.asarray(params.stds[ch], dtype=np.float64).reshape(-1)[0]
                std[name] = float(sd)
                tm = np.load(params.time_means_path)[0][ch][0:H]
                clim[name] = (np.asarray(tm, dtype=np.float64) - mu) / sd
            online[name].update(pred_ch)

            if m == 0:
                # Independent recomputation of upstream's per-member RMSE and ACC.
                my_rmse = std[name] * es.weighted_rmse(pred_ch, truth[name], w)
                my_acc = es.weighted_acc(pred_ch - clim[name], truth[name] - clim[name], w)
                xcheck[f"xcheck_max_abs_diff_rmse_{name}"] = float(
                    np.max(np.abs(my_rmse - np.asarray(rmse)[:, ch])))
                xcheck[f"xcheck_max_abs_diff_acc_{name}"] = float(
                    np.max(np.abs(my_acc - np.asarray(acc)[:, ch])))
                log(f"[xcheck] {name}: max |dRMSE|={xcheck[f'xcheck_max_abs_diff_rmse_{name}']:.3e} "
                    f"max |dACC|={xcheck[f'xcheck_max_abs_diff_acc_{name}']:.3e}")

        i24 = min(4, len(member_acc[-1]) - 1)
        log(f"member {m + 1}/{members} seed={seed0 + m} {member_secs[-1]:.1f}s "
            f"Z500 ACC@24h={member_acc[-1][i24, CHANNELS['z500']]:.4f} "
            f"ACC@last={member_acc[-1][-1, CHANNELS['z500']]:.4f}")

    result = {
        "level": np.array(level),
        "members": np.array(members),
        "seed0": np.array(seed0),
        "ic_index": np.array(ic),
        "lead_hours": np.arange(member_rmse[0].shape[0]) * STEP_HOURS,
        "member_rmse": np.stack(member_rmse),  # (N, T, 20)
        "member_acc": np.stack(member_acc),    # (N, T, 20)
        "member_seconds": np.array(member_secs),
        "synthetic": np.array(False),
    }
    for name in CHANNELS:
        scores = es.ensemble_scores(online[name], truth[name], clim[name], std[name], w)
        for k, v in scores.items():
            result[f"{name}_{k}"] = v
    for k, v in xcheck.items():
        result[k] = np.array(v)
    return result


def build_params(args):
    """Same parameter setup as upstream inference.py __main__, without argparse side effects."""
    sys.path.insert(0, args.fourcastnet_repo)
    import torch  # noqa: F401  (imported here so tests can avoid it)
    spec = importlib.util.spec_from_file_location(
        "fcn_inference", os.path.join(args.fourcastnet_repo, "inference", "inference.py"))
    inf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inf)

    config = os.path.join(args.fourcastnet_repo, "config", "AFNO.yaml")
    params = inf.YParams(os.path.abspath(config), "afno_backbone")
    params["world_size"] = 1
    params["interp"] = 0
    params["use_daily_climatology"] = False
    params["global_batch_size"] = params.batch_size
    params["experiment_dir"] = os.path.abspath(args.out_dir)
    params["best_checkpoint_path"] = args.weights
    params["resuming"] = False
    params["local_rank"] = 0
    return inf, params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fourcastnet-repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--level", type=float, required=True,
                    help="noise std in units of each channel's std (0 = control)")
    ap.add_argument("--members", type=int, required=True)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--ic", type=int, default=0,
                    help="index of the initial state in the 2018 file (0 = 2018-01-01 00:00 UTC)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True  # same as upstream

    inf, params = build_params(args)

    def seed_fn(s):
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        np.random.seed(s)

    meta = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "argv": sys.argv,
        "prediction_length": int(params.prediction_length),
    }
    print("meta:", json.dumps(meta), flush=True)

    t0 = time.time()
    res = run_ensemble(params, inf.setup, inf.autoregressive_inference, seed_fn,
                       args.level, args.members, args.seed0, args.ic,
                       log=lambda s: print(s, flush=True))
    meta["total_seconds"] = time.time() - t0
    if torch.cuda.is_available():
        meta["peak_gpu_mem_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20

    tag = f"ensemble_L{args.level:g}_N{args.members}"
    npz = os.path.join(args.out_dir, tag + ".npz")
    np.savez_compressed(npz, **res)
    with open(os.path.join(args.out_dir, tag + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {npz}\n{json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
