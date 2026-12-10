#!/usr/bin/env python
"""Compare a verification re-run (written under $VERIFY_ROOT by verify_cpu.sh / verify_gpu.sh / run_arm.sh) with
the outputs behind the committed results. Used to show that the finalized code reproduces the original runs.

Stages (each writes results/verification/<stage>.json and exits 1 if a comparison fails):
  prep      prepare_inputs.py: manifests identical, every staged FASTA / MSA / template file byte-identical
  analysis  score.py, adapter_diagnostics.py, analyze.py: metrics.csv, adapter_diagnostics.json, summary.json identical
  embed     embed.py: embeddings vs the originals (max |diff|; exact on the same GPU type, rounding otherwise)
  fit       fit_adapter.py, fit_mlp_adapter.py, msa_stats.py: penalties, fidelity, SoloSeq inputs, N_eff
  arms      run_arm.sh: re-run predictions byte-identical to the sha256 recorded in metrics.csv

Usage: python scripts/compare_outputs.py <stage> <verify dir of that stage> [arm ...]
"""
import argparse
import filecmp
import sys
from pathlib import Path

from poc_common import COMMITTED_RESULTS, env_path, read_csv, read_json, sha256_file, write_json

RIDGE_R2_TOL = 1e-5      # float64 normal equations; differences come only from GPU summation order
MLP_R2_TOL = 5e-3        # SGD on a GPU is not bitwise deterministic (atomics in backward), and GPU types differ
EMB_TOL = 1e-3           # max |diff| of an FP32 embedding between GPU types; identical on the same type
FP16_TOL = 5e-2          # training embeddings are stored in float16: a rounding flip at |x| ~ 30 is 0.016


class Comparison:
    def __init__(self, stage):
        self.stage, self.items = stage, []

    def add(self, name, ok, **detail):
        self.items.append({"comparison": name, "ok": bool(ok), **detail})
        print(f"{'SAME' if ok else 'DIFF'}  {name}  {detail if detail else ''}", flush=True)

    def finish(self, **context):
        failed = [i for i in self.items if not i["ok"]]
        write_json(COMMITTED_RESULTS / "verification" / f"{self.stage}.json",
                   {"stage": self.stage, **context, "n": len(self.items), "n_failed": len(failed), "comparisons": self.items})
        print(f"{self.stage}: {len(self.items) - len(failed)}/{len(self.items)} comparisons match")
        sys.exit(1 if failed else 0)


def same_file(a, b):
    return a.exists() and b.exists() and filecmp.cmp(a, b, shallow=False)


def tree_diff(a, b, pattern="**/*"):
    """Files that differ or exist on one side only, comparing files that match pattern under a and b."""
    fa = {p.relative_to(a) for p in a.glob(pattern) if p.is_file()}
    fb = {p.relative_to(b) for p in b.glob(pattern) if p.is_file()}
    diff = sorted(str(p) for p in fa & fb if not filecmp.cmp(a / p, b / p, shallow=False))
    return len(fa & fb), diff, sorted(map(str, fa - fb)), sorted(map(str, fb - fa))


def prep(cmp, v):
    data = env_path("POC_DATA")  # the original data
    for name in ("poc_manifest.tsv", "adapter_train_chains.tsv"):
        cmp.add(f"results/{name}", same_file(v / "results" / name, COMMITTED_RESULTS / name))
    new, old = read_json(v / "results" / "poc_inputs.json"), read_json(COMMITTED_RESULTS / "poc_inputs.json")
    common = sorted(set(new) & set(old))
    cmp.add("results/poc_inputs.json (keys present in both)", all(new[k] == old[k] for k in common),
            keys=common, new_keys=sorted(set(new) - set(old)), training_set=new.get("training_set"))
    for sub, pattern in (("fasta", "**/*.fasta"), ("msa_depth", "**/*.a3m"), ("emb/esm1b_templates", "**/*.hhr")):
        n, diff, only_new, only_old = tree_diff(v / "data" / sub, data / sub, pattern)
        cmp.add(f"data/{sub} ({pattern})", n > 0 and not diff and not only_new and not only_old,
                files=n, differ=diff[:10], only_rerun=only_new[:10], only_original=only_old[:10])
    cmp.add("data/adapter/train.fasta", same_file(v / "data" / "adapter" / "train.fasta", data / "adapter" / "train.fasta"))


def analysis(cmp, v):
    r = v / "results"
    for name in ("metrics.csv", "adapter_diagnostics.json", "summary.json"):
        cmp.add(f"results/{name}", same_file(r / name, COMMITTED_RESULTS / name))
    for f in sorted((COMMITTED_RESULTS / "figures").glob("*.png")):
        cmp.add(f"results/figures/{f.name} (informational: same pixels need the same matplotlib/freetype)",
                True, identical_bytes=same_file(r / "figures" / f.name, f))


def max_diff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.shape == b.shape else float("inf")


def embed(cmp, v):
    import torch
    from poc_adapters import load

    data = env_path("POC_DATA")
    timings = read_json(v / "results" / "embedding_timings.json")
    for model in timings:
        tags = sorted(p.stem for p in (v / "data" / "emb_raw" / model).glob("*.pt"))
        worst = max(max_diff(load(v / "data" / "emb_raw" / model / f"{t}.pt"), load(data / "emb_raw" / model / f"{t}.pt"))
                    for t in tags)
        cmp.add(f"emb_raw/{model}: 181 test-chain embeddings", len(tags) == 181 and worst < EMB_TOL,
                max_abs_diff=worst, gpu_rerun=timings[model]["gpu"])
        a, b = load(v / "data" / "adapter" / f"{model}_train.pt"), load(data / "adapter" / f"{model}_train.pt")
        same_chains = a["labels"] == b["labels"] and torch.equal(a["offsets"], b["offsets"])
        worst = max_diff(a["emb"], b["emb"])
        cmp.add(f"adapter/{model}_train.pt: training-chain embeddings (float16)", same_chains and worst < FP16_TOL,
                max_abs_diff=worst)
    check = read_json(v / "results" / "embedding_check.json", default={})
    if check:
        worst = max(c["max_abs_diff"] for c in check.values())
        cmp.add("embedding_check: ESM-1b vs OpenFold's published SoloSeq embeddings", worst < 1e-4,
                chains=len(check), max_abs_diff=worst)


def fit(cmp, v):
    from poc_adapters import load_soloseq_embedding

    data, r = env_path("POC_DATA"), v / "results"
    new, old = read_json(r / "adapter_metrics.json"), read_json(COMMITTED_RESULTS / "adapter_metrics.json")
    for k in old:
        dv = abs(new[k]["val"]["r2"] - old[k]["val"]["r2"])
        dt = abs(new[k]["test_181"]["r2"] - old[k]["test_181"]["r2"])
        cmp.add(f"ridge {k}: same penalty, same fidelity", new[k]["alpha"] == old[k]["alpha"] and max(dv, dt) < RIDGE_R2_TOL,
                alpha=new[k]["alpha"], val_r2_diff=dv, test_r2_diff=dt)
    nm, om = read_json(r / "adapter_metrics_mlp.json"), read_json(COMMITTED_RESULTS / "adapter_metrics_mlp.json")
    d0 = abs(nm["val_at_init_equals_train_split_ridge"]["r2"] - om["val_at_init_equals_train_split_ridge"]["r2"])
    cmp.add("MLP adapter: starting point (train-split ridge) reproduces", d0 < RIDGE_R2_TOL, val_r2_diff=d0)
    dv, dt = abs(nm["val"]["r2"] - om["val"]["r2"]), abs(nm["test_181"]["r2"] - om["test_181"]["r2"])
    cmp.add("MLP adapter: final fidelity within SGD nondeterminism", max(dv, dt) < MLP_R2_TOL,
            val_r2=[om["val"]["r2"], nm["val"]["r2"]], test_r2=[om["test_181"]["r2"], nm["test_181"]["r2"]],
            gpu=[om["gpu"], nm["gpu"]])
    cmp.add("msa_stats.tsv", same_file(r / "msa_stats.tsv", COMMITTED_RESULTS / "msa_stats.tsv"))
    for arm in ("esm1b", "esm1b_templates", "zeros", "esm2_650m_raw", "esm2_35m_adapter", "esm2_150m_adapter",
                "esm2_650m_adapter", "esm2_3b_adapter", "esm2_650m_mlp_adapter"):
        tags = sorted(p.name for p in (v / "data" / "emb" / arm).iterdir())
        worst = max(max_diff(load_soloseq_embedding(v / "data" / "emb" / arm / t / f"{t}.pt"),
                             load_soloseq_embedding(data / "emb" / arm / t / f"{t}.pt")) for t in tags)
        if arm == "esm2_650m_mlp_adapter":  # SGD-trained: reported, judged by the fidelity comparison above
            cmp.add(f"emb/{arm}: SoloSeq inputs ({len(tags)} chains), informational", True, max_abs_diff=worst)
        else:  # copies of the raw embeddings must be exact; ridge outputs may differ by GPU rounding
            tol = 0.0 if arm in ("esm1b", "esm1b_templates", "zeros", "esm2_650m_raw") else EMB_TOL
            cmp.add(f"emb/{arm}: SoloSeq inputs ({len(tags)} chains)", len(tags) > 0 and worst <= tol, max_abs_diff=worst)


def arms(cmp, v, names):
    recorded = {(r["arm"], r["tag"]): r["pdb_sha256"] for r in read_csv(COMMITTED_RESULTS / "metrics.csv") if r["pdb_sha256"]}
    for arm in names:
        tags = sorted(t for a, t in recorded if a == arm)
        found = {t: next((v / "runs" / arm / "predictions").glob(f"{t}_*_unrelaxed.pdb"), None) for t in tags}
        differ = [t for t, f in found.items() if f is None or sha256_file(f) != recorded[(arm, t)]]
        cmp.add(f"runs/{arm}: predictions byte-identical to the original run", tags and not differ,
                identical=len(tags) - len(differ), expected=len(tags), differ=differ[:10])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prep", "analysis", "embed", "fit", "arms"])
    ap.add_argument("verify_dir", type=Path)
    ap.add_argument("arms", nargs="*", help="arms stage: arm names to compare")
    args = ap.parse_args()
    cmp = Comparison(args.stage)
    if args.stage == "arms":
        arms(cmp, args.verify_dir, args.arms)
    else:
        {"prep": prep, "analysis": analysis, "embed": embed, "fit": fit}[args.stage](cmp, args.verify_dir)
    cmp.finish(verify_dir=str(args.verify_dir), original_data=str(env_path("POC_DATA")))


if __name__ == "__main__":
    main()
