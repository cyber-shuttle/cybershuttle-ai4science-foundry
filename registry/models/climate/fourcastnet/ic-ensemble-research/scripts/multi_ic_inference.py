#!/usr/bin/env python3
"""Run the unperturbed FourCastNet rollout from every usable initial state in the
bundled 2018 file, and save the fields of the first one for the diagnostics.

The bundle holds N_STATES consecutive 6 h states (40). Starting at index `ic` leaves
N_STATES - ic states to verify against, so the rollout length is shortened to match
(upstream slices valid_data[ic : ic + prediction_length] and would index past the end
of the file if prediction_length stayed at 40). Starts 6 h apart are strongly
correlated, so this is a probe of start-time sensitivity, not independent samples.

Usage (inside the Slurm job in slurm/run_a6.sbatch):
    python scripts/multi_ic_inference.py --fourcastnet-repo ~/FourCastNet \
        --weights <backbone.ckpt> --out-dir <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ensemble_inference as ei  # noqa: E402

CHANNELS = ei.CHANNELS
STEP_HOURS = 6


def run_multi_ic(params, setup_fn, infer_fn, min_steps=6, save_fields_ic=0, log=print):
    data, model = setup_fn(params)
    n_states = len(data)
    params["perturb"] = False
    params["log_to_screen"] = False
    ics = list(range(0, n_states - min_steps + 1))
    acc = np.full((len(ics), n_states, 20), np.nan)
    acc_unw = np.full_like(acc, np.nan)
    rmse = np.full_like(acc, np.nan)
    secs = []
    fields = {}
    for k, ic in enumerate(ics):
        params["prediction_length"] = n_states - ic
        t0 = time.time()
        out = infer_fn(params, ic, data, model)
        secs.append(time.time() - t0)
        T = n_states - ic
        rmse[k, :T] = np.asarray(out[2][0])
        acc[k, :T] = np.asarray(out[3][0])
        acc_unw[k, :T] = np.asarray(out[4][0])
        if ic == save_fields_ic:
            for name, ch in CHANNELS.items():
                fields[f"{name}_pred"] = np.asarray(out[1][0][:, ch], dtype=np.float32)
                fields[f"{name}_truth"] = np.asarray(out[0][0][:, ch], dtype=np.float32)
        log(f"ic {ic:2d} T={T:2d} {secs[-1]:.1f}s Z500 ACC@last={acc[k, T - 1, CHANNELS['z500']]:.4f}")
    res = {"ics": np.array(ics), "lead_hours": np.arange(n_states) * STEP_HOURS,
           "acc": acc, "acc_unweighted": acc_unw, "rmse": rmse,
           "seconds": np.array(secs), "synthetic": np.array(False)}
    return res, fields


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fourcastnet-repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-steps", type=int, default=6,
                    help="shortest rollout to run (6 states = 30 h)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    inf, params = ei.build_params(args)

    t0 = time.time()
    res, fields = run_multi_ic(params, inf.setup, inf.autoregressive_inference,
                               min_steps=args.min_steps, log=lambda s: print(s, flush=True))
    meta = {"torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "total_seconds": time.time() - t0,
            "n_ics": int(len(res["ics"]))}
    if torch.cuda.is_available():
        meta["peak_gpu_mem_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    paths = {k: str(params[k]) for k in ("inf_data_path", "global_means_path",
                                         "global_stds_path", "time_means_path")}
    np.savez_compressed(os.path.join(args.out_dir, "multi_ic.npz"), **res)
    np.savez_compressed(os.path.join(args.out_dir, "ic0_fields.npz"), **fields)
    with open(os.path.join(args.out_dir, "multi_ic.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(args.out_dir, "paths.json"), "w") as f:
        json.dump(paths, f, indent=2)
    print("saved", args.out_dir, json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
