#!/usr/bin/env python
"""Compute cost of the PoC from recorded data only: Slurm accounting, OpenFold's per-target timings, ESM timings.

- Wall time and GPU-hours per pipeline step and per GPU type (job_accounting.tsv, all jobs incl. failed ones)
- Queue wait (start - submit) per job
- OpenFold GPU seconds per target: median per arm and model family, split by GPU type (metrics.csv inference_s;
  GPU type of each arm from its log, summary.json arm_runs)
- PLM embedding cost per chain (embedding_timings.json)
- Writes benchmark.json in $POC_RESULTS. Needs only Python 3 and numpy (login node, < 1 s).

Usage: python scripts/benchmark_summary.py
"""
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

from poc_common import load_arms, read_csv, read_json, read_tsv, results_dir, write_json


def seconds(hms):
    """Slurm [D-]HH:MM:SS -> seconds."""
    days, _, hms = hms.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return int(days or 0) * 86400 + h * 3600 + m * 60 + s


def gpu_type(tres):
    m = re.search(r"gres/gpu:([a-z0-9_]+)=", tres or "")
    return m.group(1) if m else None


def main():
    results = results_dir()
    jobs = read_tsv(results / "job_accounting.tsv")
    roles = {r["job"]: r for r in read_tsv(results / "slurm_jobs.tsv")}
    steps, by_gpu, waits = defaultdict(lambda: {"jobs": 0, "wall_s": 0, "gpu_h": 0.0}), defaultdict(float), []
    for j in jobs:
        base = j["JobID"].split("_")[0]
        role = roles.get(base, {})
        el, gpu = seconds(j["Elapsed"]), gpu_type(j["AllocTRES"])
        key = f"{role.get('step', j['JobName'])} [{role.get('status', '?')}]"
        steps[key]["jobs"] += 1
        steps[key]["wall_s"] += el
        if gpu:
            steps[key]["gpu_h"] += el / 3600
            by_gpu[gpu] += el / 3600
        if j["Start"] not in ("None", "Unknown", ""):
            wait = (datetime.fromisoformat(j["Start"]) - datetime.fromisoformat(j["Submit"])).total_seconds()
            waits.append({"job": j["JobID"], "step": role.get("step"), "queue_wait_min": round(wait / 60, 1),
                          "elapsed_min": round(el / 60, 1), "gpu": gpu, "state": j["State"]})
    gpu_h_all = sum(by_gpu.values())
    gpu_h_final = sum(s["gpu_h"] for k, s in steps.items() if k.endswith("[final]"))

    summary = read_json(results / "summary.json")
    arms = load_arms()
    gpu_of_arm = {a: r["gpu"] for a, r in summary.get("arm_runs", {}).items()}
    per_target = defaultdict(lambda: defaultdict(list))
    per_arm = {}
    for arm, rows in _by_arm(read_csv(results / "metrics.csv")).items():
        t = [float(r["inference_s"]) for r in rows if r["inference_s"]]
        if not t:
            continue
        gpu = gpu_of_arm.get(arm, "NVIDIA H200 (recipe run)" if arms[arm]["model"] == "reference" else None)
        family = "msa" if arms[arm]["model"] in ("msa", "reference") else "soloseq"
        per_arm[arm] = {"gpu": gpu, "n": len(t), "median_s": float(np.median(t)), "total_s": float(np.sum(t))}
        per_target[family][gpu].extend(t)
    families = {f: {g: {"n_predictions": len(v), "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90))}
                    for g, v in sorted(gs.items())} for f, gs in per_target.items()}
    emb = read_json(results / "embedding_timings.json")
    out = {
        "gpu_hours_all_jobs": round(gpu_h_all, 2),
        "gpu_hours_final_jobs": round(gpu_h_final, 2),
        "gpu_hours_by_type": {g: round(h, 2) for g, h in sorted(by_gpu.items())},
        "cpu_job_wall_min": round(sum(s["wall_s"] for k, s in steps.items() if s["gpu_h"] == 0) / 60, 1),
        "steps": {k: {"jobs": s["jobs"], "wall_min": round(s["wall_s"] / 60, 1), "gpu_hours": round(s["gpu_h"], 2)}
                  for k, s in steps.items()},
        "openfold_seconds_per_target": families,
        "openfold_seconds_per_target_by_arm": per_arm,
        "embedding_ms_per_chain": {m: {"gpu": v["gpu"], "per_chain_ms": round(v["per_chain_ms"], 1),
                                       "peak_mem_GiB": round(v["peak_mem_GiB"], 2), "params_M": round(v["params_M"])}
                                   for m, v in emb.items()},
        "queue": waits,
        "sources": ["job_accounting.tsv", "slurm_jobs.tsv", "metrics.csv (inference_s)", "summary.json (arm_runs)",
                    "embedding_timings.json"],
    }
    write_json(results / "benchmark.json", out)
    print(f"GPU-hours: {out['gpu_hours_all_jobs']} all jobs, {out['gpu_hours_final_jobs']} final jobs; by type {out['gpu_hours_by_type']}")
    for f, gs in families.items():
        for g, s in gs.items():
            print(f"{f:8s} {g:28s} n={s['n_predictions']:5d} median {s['median_s']:.2f} s/target, p90 {s['p90_s']:.2f}")
    for m, v in out["embedding_ms_per_chain"].items():
        print(f"{m:24s} {v['per_chain_ms']:7.1f} ms/chain on {v['gpu']}")


def _by_arm(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["arm"]].append(r)
    return out


if __name__ == "__main__":
    main()
