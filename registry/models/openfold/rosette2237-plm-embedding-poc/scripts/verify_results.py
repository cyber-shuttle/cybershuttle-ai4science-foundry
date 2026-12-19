#!/usr/bin/env python
"""Consistency checks of the PoC's committed results (no GPU, no network; seconds on a login node).

Checks that the files in results/ agree with each other and with config/arms.tsv: every arm has every
prediction scored, summary.json's statistics recompute from metrics.csv, the controls hold, the Slurm logs
show complete runs, and the validation checks (embeddings, leakage, RNG order) have the expected form.

With --data it also checks the large files under $POC_ROOT against the checksums recorded in results/:
every predicted structure (metrics.csv pdb_sha256), every full MSA and test sequence (poc_manifest.tsv),
and the adapter training FASTA (poc_inputs.json). Add --weights to re-hash the 17 GB of weights (~2 min).

Usage: python scripts/verify_results.py [--data [--weights]] [--results DIR] [--report FILE]
       (--data needs 'source scripts/config.sh'; the default checks need only Python 3 and numpy)
Exit status 1 if any check fails; the report is also written to <results>/verification/verify_results.json.
"""
import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poc_common import (LOGS, N_EXPECTED, POC_DIR, arm_groups, env_path, load_arms, read_csv, read_json, read_tsv,
                        results_dir, sha256_file, sha256_text, test_groups, write_json)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
TOL = 1e-9


class Report:
    def __init__(self):
        self.items = []

    def check(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
        return ok

    @property
    def failed(self):
        return [i for i in self.items if not i["ok"]]


def check_registry(rep, arms):
    tasks = sorted(a["task"] for a in arms.values() if a["task"] is not None)
    rep.check("arms.tsv: task ids are 0..N-1 without gaps", tasks == list(range(len(tasks))), f"{len(tasks)} tasks")
    refs = [n for n, a in arms.items() if a["model"] == "reference"]
    rep.check("arms.tsv: the two recipe reference arms are present", refs == ["msa_full", "msa_full_templates"], refs)


def check_manifest(rep, manifest, groups):
    tags = [r["tag"] for r in manifest]
    rep.check("poc_manifest.tsv: 181 unique chains", len(tags) == 181 and len(set(tags)) == 181, len(tags))
    rep.check("poc_manifest.tsv: 109 msa109 + 72 post72",
              all(len(groups[g]) == N_EXPECTED[g] for g in ("msa109", "post72")),
              {g: len(groups[g]) for g in ("msa109", "post72")})
    ok = all(HEX64.match(r["seq_sha256"]) for r in manifest) and \
        all(HEX64.match(r["msa_full_sha256"]) and int(r["n_msa_dedup"]) >= 1 for r in manifest if r["group"] == "msa109")
    rep.check("poc_manifest.tsv: sequence and MSA checksums recorded", ok)


def check_metrics(rep, rows, arms, groups):
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    rep.check("metrics.csv: arms match config/arms.tsv", sorted(by_arm) == sorted(arms),
              f"{len(by_arm)} arms; missing {sorted(set(arms) - set(by_arm))}, unknown {sorted(set(by_arm) - set(arms))}")
    rep.check("metrics.csv: 2,865 rows", len(rows) == 2865, len(rows))
    missing = [f"{r['arm']}/{r['tag']}" for r in rows if not r["lddt_ca"]]
    rep.check("metrics.csv: every prediction scored", not missing, f"{len(missing)} missing {missing[:5]}")
    bad = []
    for arm, rs in by_arm.items():
        if arm in arms and sorted(r["tag"] for r in rs) != groups[arms[arm]["targets"]]:
            bad.append(arm)
    rep.check("metrics.csv: each arm covers exactly its target set (109 or 181)", not bad, bad)
    group_of = {t: g for g in ("msa109", "post72") for t in groups[g]}
    rep.check("metrics.csv: group column matches poc_manifest.tsv", all(group_of.get(r["tag"]) == r["group"] for r in rows))
    scored = [r for r in rows if r["lddt_ca"]]
    in_range = all(0 <= float(r["lddt_ca"]) <= 1 and 0 <= float(r["gdt_ts"]) <= 1 and float(r["rmsd_ca"]) >= 0
                   and 0 <= float(r["plddt"]) <= 100 for r in scored)
    rep.check("metrics.csv: lDDT-Ca, GDT-TS in [0, 1], RMSD >= 0, pLDDT in [0, 100]", in_range)
    rep.check("metrics.csv: every prediction has a sha256", all(HEX64.match(r["pdb_sha256"]) for r in scored))
    sha = {(r["arm"], r["tag"]): r["pdb_sha256"] for r in scored}
    same = sum(sha.get(("msa_full_rewrite", t)) == sha.get(("msa_full", t)) for t in groups["msa109"])
    rep.check("control: msa_full_rewrite is byte-identical to the recipe's msa_full", same == 109, f"{same}/109")
    return by_arm


def check_summary(rep, summary, by_arm, arms, groups):
    lddt = {arm: {r["tag"]: float(r["lddt_ca"]) for r in rs if r["lddt_ca"]} for arm, rs in by_arm.items()}
    worst, bad_ci = 0.0, []
    for arm, gs in summary["arms"].items():
        expected = arm_groups(arms[arm])
        if sorted(gs) != sorted(expected):
            bad_ci.append(f"{arm}: groups {sorted(gs)}")
        for g, s in gs.items():
            vals = [lddt[arm][t] for t in groups[g] if t in lddt[arm]]
            worst = max(worst, abs(np.mean(vals) - s["mean_lddt_ca"]))
            if s["n"] != len(vals) or s["n_missing"] != 0 or not s["ci95"][0] <= s["mean_lddt_ca"] <= s["ci95"][1]:
                bad_ci.append(f"{arm}/{g}")
    rep.check("summary.json: per-arm means recompute from metrics.csv (lDDT-Ca rounded to 4 decimals)",
              worst < 5e-5, f"max |diff| {worst:.2e}")
    rep.check("summary.json: complete arms, CIs contain the mean", not bad_ci, bad_ci[:5])
    base = np.array([lddt["msa_full"][t] for t in groups["msa109"]])
    worst = max(abs(np.mean([lddt[a][t] for t in groups["msa109"]]) - base.mean() - p["mean_diff"])
                for a, p in summary["paired_vs_msa_full_msa109"].items())
    rep.check("summary.json: paired differences vs full MSA recompute", worst < 5e-5, f"max |diff| {worst:.2e}")
    c = summary.get("control_msa_full_rewrite_byte_identical", {})
    rep.check("summary.json: control recorded as 109/109", c == {"identical": 109, "of": 109}, c)
    eq = summary["equivalent_msa_depth"].get("soloseq_esm1b", {})
    ci = eq.get("equivalent_depth_ci95", [math.nan, math.nan])
    rep.check("summary.json: ESM-1b MSA-equivalent depth inside its CI",
              eq.get("equivalent_depth") is not None and ci[0] <= eq["equivalent_depth"] <= ci[1],
              f"{eq.get('equivalent_depth')} [{ci[0]}, {ci[1]}]")
    runs = summary.get("arm_runs", {})
    rep.check("summary.json: a log is recorded for every PoC arm",
              sorted(runs) == sorted(a for a in arms if arms[a]["task"] is not None) and
              all((LOGS / r["log"]).exists() for r in runs.values()), f"{len(runs)} arms")


def check_logs(rep, arms):
    final = {}
    for f in sorted(LOGS.glob("plmpoc-arm-*.out")):
        text = f.read_text(errors="replace")
        m, p = re.search(r"arm=(\S+) ", text), re.search(r"^predictions: (\d+)$", text, re.M)
        if m and p:
            final[m.group(1)] = int(p.group(1))
    bad = {a: final.get(a) for a, spec in arms.items()
           if spec["task"] is not None and final.get(a) != N_EXPECTED[spec["targets"]]}
    rep.check("logs: every arm's final log reports all predictions", not bad, bad or f"{len(final)} arms")
    for pattern, what in (("plmpoc-setup-*.out", "setup"), ("plmpoc-embed-*.out", "embeddings"),
                          ("plmpoc-mlp-*.out", "MLP adapter"), ("plmpoc-rngcheck-*.out", "RNG check"),
                          ("plmpoc-score-*.out", "scoring")):
        rep.check(f"logs: {what} log present", any(LOGS.glob(pattern)))


def check_side_results(rep, results, manifest, groups):
    emb = read_json(results / "embedding_check.json")
    rep.check("embedding_check.json: our ESM-1b equals OpenFold's SoloSeq training embeddings",
              len(emb) >= 1 and all(v["max_abs_diff"] < 1e-4 and v["mean_cosine"] > 0.9999 for v in emb.values()),
              f"{len(emb)} chains, max |diff| {max(v['max_abs_diff'] for v in emb.values()):.1e}")
    leak = read_json(results / "soloseq_leakage_check.json")
    rep.check("soloseq_leakage_check.json: no test chain in SoloSeq's training set, training ends before the test window",
              leak["test_chains_in_training_embeddings"] == [] and leak["latest_release_date"] < leak["earliest_test_cameo_date"]
              and leak["n_test_chains"] == 181, f"latest {leak['latest_release_date']} < {leak['earliest_test_cameo_date']}")
    rng = read_json(results / "rng_order_check.json")
    rep.check("rng_order_check.json: 3 chains; the first-processed chain (positive control) is byte-identical",
              len(rng) == 3 and rng.get("7lew_B", {}).get("byte_identical") is True,
              {t: v["byte_identical"] for t, v in rng.items()})
    stats = read_tsv(results / "msa_stats.tsv")
    n_dedup = {r["tag"]: int(r["n_msa_dedup"]) for r in manifest if r["group"] == "msa109"}
    rep.check("msa_stats.tsv: 109 chains; N_seq equals the deduplicated MSA size in the manifest",
              sorted(r["tag"] for r in stats) == groups["msa109"] and all(int(r["n_seq"]) == n_dedup[r["tag"]] for r in stats)
              and all(1 <= float(r["n_eff"]) <= int(r["n_seq"]) for r in stats))
    inputs = read_json(results / "poc_inputs.json")
    train = read_tsv(results / "adapter_train_chains.tsv")
    test_pdbs = {t.split("_")[0] for t in groups["all181"]}
    rep.check("adapter_train_chains.tsv: 2,000 unique chains released by the cutoff, 50-600 residues, no test entry",
              len(train) == inputs["n_train"] == 2000 and len({r["chain"] for r in train}) == 2000
              and all(r["release_date"] <= inputs["cutoff"] and 50 <= int(r["length"]) <= 600 for r in train)
              and not {r["chain"].split("_")[0] for r in train} & test_pdbs,
              f"cutoff {inputs['cutoff']}")
    adapter = read_json(results / "adapter_metrics.json")
    rep.check("adapter_metrics.json: four ESM-2 sizes; chosen penalty is the best on validation",
              sorted(adapter) == ["esm2_150m", "esm2_35m", "esm2_3b", "esm2_650m"] and
              all(m["val"]["r2"] == max(v["r2"] for v in m["alpha_scan_val"].values()) for m in adapter.values()))
    mlp = read_json(results / "adapter_metrics_mlp.json")
    ridge650 = adapter["esm2_650m"]
    rep.check("adapter_metrics_mlp.json: MLP starts from the train-split ridge map (validation R^2 equals ridge's)",
              abs(mlp["val_at_init_equals_train_split_ridge"]["r2"] - ridge650["val"]["r2"]) < 1e-4 and mlp["ridge_alpha"] == ridge650["alpha"],
              f"{mlp['val_at_init_equals_train_split_ridge']['r2']:.4f} vs {ridge650['val']['r2']:.4f}")
    diag = read_json(results / "adapter_diagnostics.json")
    rep.check("adapter_diagnostics.json: all SoloSeq input arms diagnosed", len(diag["arms"]) == 7, sorted(diag["arms"]))
    sums = [line.split() for line in (results / "weights.sha256").read_text().splitlines() if line.strip()]
    rep.check("weights.sha256: SoloSeq + 5 ESM checkpoints (+ contact heads) recorded",
              len(sums) == 11 and all(HEX64.match(s[0]) for s in sums), f"{len(sums)} files")
    figs = [results / "figures" / f for f in ("msa_depth_curve.png", "per_target_neff.png", "adapter_scaling.png")]
    rep.check("figures: three PNG figures present",
              all(f.exists() and f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for f in figs))
    acct = results / "job_accounting.tsv"
    if acct.exists():
        jobs = read_tsv(acct)
        states = Counter(r["State"].split()[0] for r in jobs)
        rep.check("job_accounting.tsv: Slurm accounting of the runs recorded", len(jobs) > 0, dict(states))


def check_data(rep, rows, manifest, results, weights):
    """Large files under POC_ROOT / OF_ROOT against the checksums in results/."""
    poc_runs, of_runs, data = env_path("POC_RUNS"), env_path("OF_RUNS"), env_path("POC_DATA")
    arms = load_arms()
    bad, n = [], 0
    for r in rows:
        if not r["pdb_sha256"]:
            continue
        a = arms[r["arm"]]
        run = of_runs / a["inputs"] if a["model"] == "reference" else poc_runs / r["arm"]
        f = next(run.glob(f"predictions/{r['tag']}_*_unrelaxed.pdb"), None)
        n += 1
        if f is None or sha256_file(f) != r["pdb_sha256"]:
            bad.append(f"{r['arm']}/{r['tag']}")
    rep.check("data: every predicted structure on disk matches metrics.csv", not bad, f"{n - len(bad)}/{n} {bad[:5]}")
    bad = [r["tag"] for r in manifest if r["group"] == "msa109"
           and sha256_file(data / "msa_depth" / "full" / r["tag"] / "msa.a3m") != r["msa_full_sha256"]]
    rep.check("data: full MSAs match poc_manifest.tsv", not bad, bad[:5])
    bad = []
    for r in manifest:
        lines = (data / "fasta" / "all181" / f"{r['tag']}.fasta").read_text().split("\n")
        if sha256_text(lines[1]) != r["seq_sha256"]:
            bad.append(r["tag"])
    rep.check("data: test sequences match poc_manifest.tsv", not bad, bad[:5])
    inputs = read_json(results / "poc_inputs.json")
    if "train_fasta_sha256" in inputs:
        rep.check("data: adapter training FASTA matches poc_inputs.json",
                  sha256_file(data / "adapter" / "train.fasta") == inputs["train_fasta_sha256"])
    if weights:
        root = env_path("POC_WEIGHTS")
        bad = [p for s, p in (line.split() for line in (results / "weights.sha256").read_text().splitlines())
               if sha256_file(root / p) != s]
        rep.check("data: weights match weights.sha256", not bad, bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None, help="results directory (default: $POC_RESULTS or results/)")
    ap.add_argument("--data", action="store_true", help="also check large files under $POC_ROOT against the checksums")
    ap.add_argument("--weights", action="store_true", help="with --data: also re-hash the model weights")
    ap.add_argument("--report", type=Path, default=None,
                    help="where to write the JSON report (default: <results>/verification/verify_results.json)")
    args = ap.parse_args()
    results = args.results or results_dir()
    rep = Report()
    arms = load_arms()
    manifest = read_tsv(results / "poc_manifest.tsv")
    groups = test_groups(manifest)
    rows = read_csv(results / "metrics.csv")
    check_registry(rep, arms)
    check_manifest(rep, manifest, groups)
    by_arm = check_metrics(rep, rows, arms, groups)
    check_summary(rep, read_json(results / "summary.json"), by_arm, arms, groups)
    check_logs(rep, arms)
    check_side_results(rep, results, manifest, groups)
    if args.data:
        check_data(rep, rows, manifest, results, args.weights)
    n_fail = len(rep.failed)
    print(f"\n{len(rep.items) - n_fail}/{len(rep.items)} checks passed")
    write_json(args.report or results / "verification" / "verify_results.json",
               {"results": str(results.relative_to(POC_DIR) if results.is_relative_to(POC_DIR) else results),
                "data_checked": args.data, "weights_checked": args.weights,
                "passed": len(rep.items) - n_fail, "failed": n_fail, "checks": rep.items})
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
