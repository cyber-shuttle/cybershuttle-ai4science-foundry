#!/usr/bin/env python3
"""Analyze the MSA-depth runs (CPU only, no GPU needed).

Reads every runs/<run>/depth-<N>/measurements.csv, the full-MSA baseline in
baseline/, and the recipe's full alignments and reference structures, and
writes to analysis/:

  summary.csv / summary.md     all runs plus the full-MSA control, one row per
                               (run, protein, depth); summary.md has the A100 table
  gpu_reproducibility.csv      A100 vs L40S for every protein and depth
  msa_diversity.csv            sequences and effective sequences (Neff) the model
                               saw at each depth
  templates.csv                best hit of the template search for each protein
  residues.csv                 per-residue pLDDT and per-residue lDDT-Ca for the
                               A100 runs and the baseline
  residue_confidence.csv       per run: how well per-residue pLDDT tracks accuracy
  gated_workflow.csv           "shallow MSA first, full search only if not confident"

Run with the recipe's Conda environment (needs numpy, scipy, Biopython):
  conda activate openfold-env
  python scripts/analyze_msa_depth.py
RECIPE_DIR defaults to ../yuhwa-l-reproducible-inference.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
RECIPE = Path(os.environ.get("RECIPE_DIR", HERE.parent / "yuhwa-l-reproducible-inference")).resolve()
sys.path.insert(0, str(RECIPE / "scripts"))
from structure_metrics import load_ca, match_residues  # noqa: E402  (from the recipe)

OUT = HERE / "analysis"
OUT.mkdir(exist_ok=True)
PRIMARY = "a100-7247623"   # same card as the baseline
SECONDARY = "l40s-7247593"
DEPTH_ORDER = {"1": 0, "8": 1, "32": 2, "128": 3, "full": 4}
# OpenFold model_1_ptm in prediction mode reads at most 512 clustered rows plus
# 5,120 extra rows, so more sequences than this never reach the network.
MAX_ROWS = 512 + 5120
COLS = ["run", "target", "length", "depth", "gpu", "status", "time_s_median", "peak_alloc_gib",
        "mean_plddt", "ptm", "mean_pae", "tm_score", "lddt_ca", "rmsd_ca"]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, cols):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote analysis/{name} ({len(rows)} rows)")


proteins = {r["target"]: r for r in csv.DictReader(open(RECIPE / "proteins.tsv"), delimiter="\t")}

# ---------------------------------------------------------------- summary
rows = []
for run_dir in sorted((HERE / "runs").iterdir()):
    for d in run_dir.glob("depth-*"):
        for r in read_csv(d / "measurements.csv"):
            rows.append(dict(r, run=run_dir.name, depth=d.name.split("-")[1],
                             result_dir=str(d / r["target"])))
targets = sorted({r["target"] for r in rows}, key=lambda t: int(proteins[t]["residues"]))
baseline = next((HERE / "baseline").glob("measurements-*.csv"))
for r in read_csv(baseline):
    if r["target"] in targets:
        rows.append(dict(r, run="baseline-" + baseline.stem.split("-")[1], depth="full",
                         result_dir=str(RECIPE / "results/measurements" / r["target"])))
rows.sort(key=lambda r: (r["run"], int(r["length"]), DEPTH_ORDER[r["depth"]]))
write_csv("summary.csv", rows, COLS)


def fmt(v, nd):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return v or "-"


md = ["| Protein | Residues | MSA depth | Time (s) | Peak memory (GiB) | Mean pLDDT | pTM | TM-score | lDDT | RMSD (Å) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted((r for r in rows if r["run"] == PRIMARY or r["depth"] == "full"),
                key=lambda r: (int(r["length"]), DEPTH_ORDER[r["depth"]])):
    md.append(f"| {r['target']} | {r['length']} | {r['depth']} | {fmt(r['time_s_median'], 1)} | "
              f"{fmt(r['peak_alloc_gib'], 2)} | {fmt(r['mean_plddt'], 1)} | {fmt(r['ptm'], 2)} | "
              f"{fmt(r['tm_score'], 3)} | {fmt(r['lddt_ca'], 3)} | {fmt(r['rmsd_ca'], 2)} |")
(OUT / "summary.md").write_text(
    f"MSA-depth sweep, run {PRIMARY} (one NVIDIA A100-PCIE-40GB). \"full\" is the full-MSA "
    f"baseline ({baseline.name}, same card). One forward pass per setting, no warm-up, so the "
    "depth-1 time of the first protein includes one-time setup.\n\n" + "\n".join(md) + "\n")
print("wrote analysis/summary.md")

# ---------------------------------------------------- GPU reproducibility
by_key = {(r["run"], r["target"], r["depth"]): r for r in rows}
repro = []
for t in targets:
    for dpt in ["1", "8", "32", "128"]:
        a, b = by_key.get((PRIMARY, t, dpt)), by_key.get((SECONDARY, t, dpt))
        if not (a and b):
            continue
        row = {"target": t, "depth": dpt}
        for m in ["tm_score", "lddt_ca", "rmsd_ca", "mean_plddt", "ptm"]:
            row[f"{m}_a100"], row[f"{m}_l40s"] = a[m], b[m]
            row[f"{m}_diff"] = round(float(b[m]) - float(a[m]), 3)
        row["time_ratio_l40s_over_a100"] = round(float(b["time_s_median"]) / float(a["time_s_median"]), 2)
        repro.append(row)
write_csv("gpu_reproducibility.csv", repro, list(repro[0]))
for m in ["tm_score", "lddt_ca", "mean_plddt", "ptm"]:
    print(f"  A100 vs L40S max |diff| {m}: {max(abs(r[f'{m}_diff']) for r in repro)}")

# ---------------------------------------------------------- MSA diversity
AA = "ACDEFGHIKLMNPQRSTVWY"
ENC = np.full(256, 20, dtype=np.int8)  # 20 = gap / unknown
for i, a in enumerate(AA):
    ENC[ord(a)] = i


def a3m_seqs(path):
    seqs, cur = [], None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if cur is not None:
                seqs.append("".join(cur))
            cur = []
        elif cur is not None:
            cur.append(re.sub("[a-z.]", "", line))  # drop insertions relative to the query
    if cur is not None:
        seqs.append("".join(cur))
    return seqs


def sto_seqs(path):
    order, parts = [], {}
    for line in open(path):
        if not line.strip() or line.startswith(("#", "//")):
            continue
        name, s = line.split()[:2]
        if name not in parts:
            order.append(name)
            parts[name] = []
        parts[name].append(s)
    aligned = ["".join(parts[n]) for n in order]
    keep = [i for i, c in enumerate(aligned[0]) if c not in "-."]  # query columns
    return ["".join(s[i] for i in keep).upper().replace(".", "-") for s in aligned]


def neff(seqs, identity=0.8):
    """Effective number of sequences: each sequence weighted by 1 / (number of
    sequences at >= 80% identity to it), identity over all query columns with
    gaps counted as a symbol (as in trRosetta)."""
    x = ENC[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), -1)
    n, length = x.shape
    counts = np.zeros(n)
    for i in range(0, n, 64):
        same = (x[i:i + 64, None, :] == x[None, :, :]).sum(-1) / length
        counts[i:i + 64] = (same >= identity).sum(-1)
    return float((1.0 / counts).sum())


diversity = []
for t in targets:
    p = proteins[t]
    adir = RECIPE / p["alignments"] / t
    files = {"uniref90": sto_seqs(adir / "uniref90_hits.sto"),
             "bfd_uniref": a3m_seqs(adir / "bfd_uniref_hits.a3m"),
             "mgnify": sto_seqs(adir / "mgnify_hits.sto")}
    length = len(files["bfd_uniref"][0])
    for dpt in ["1", "8", "32", "128", "full"]:
        n = None if dpt == "full" else int(dpt)
        merged, seen = [], set()
        for seqs in files.values():  # deduplicated, as OpenFold does
            for s in seqs[:n]:
                if len(s) == length and s not in seen:
                    seen.add(s)
                    merged.append(s)
        used = merged[:MAX_ROWS]
        diversity.append({"target": t, "length": length, "depth": dpt,
                          **{f"seqs_{k}": len(v[:n]) for k, v in files.items()},
                          "unique_seqs": len(merged), "seqs_used": len(used),
                          "neff80": round(neff(used), 1)})
        print(f"  {t} depth {dpt}: {len(merged)} unique sequences, Neff {diversity[-1]['neff80']}")
write_csv("msa_diversity.csv", diversity, list(diversity[0]))

# -------------------------------------------------------------- templates
templates = []
for t in targets:
    hhr = (RECIPE / proteins[t]["alignments"] / t / "hhsearch_output.hhr").read_text().splitlines()
    i = next(k for k, l in enumerate(hhr) if l.lstrip().startswith("No Hit"))
    first = hhr[i + 1]
    m = re.match(r"\s*1\s+(\S+)\s+(.*?)\s+(\d+\.\d+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(\d+)\s+(\d+)-(\d+)", first)
    hit, desc, prob, cols, q0, q1 = m.groups()
    templates.append({"target": t, "length": proteins[t]["residues"], "top_hit": hit,
                      "description": desc.rstrip(";"), "probability": prob, "aligned_columns": cols,
                      "query_range": f"{q0}-{q1}",
                      "coverage": round(int(cols) / int(proteins[t]["residues"]), 2)})
write_csv("templates.csv", templates, list(templates[0]))

# --------------------------------------------- per-residue confidence vs accuracy


def per_residue_lddt(x, y, radius=15.0, thresholds=(0.5, 1.0, 2.0, 4.0)):
    dx = np.linalg.norm(x[:, None] - x[None], axis=-1)
    dy = np.linalg.norm(y[:, None] - y[None], axis=-1)
    pairs = (dy < radius) & ~np.eye(len(y), dtype=bool)
    err = np.abs(dx - dy)
    score = np.mean([((err < c) & pairs).sum(1) for c in thresholds], axis=0)
    return score / np.maximum(pairs.sum(1), 1)


residues, conf = [], []
for r in rows:
    if r["run"] not in (PRIMARY,) and r["depth"] != "full":
        continue
    rd = Path(r["result_dir"])
    pred = next((rd / "predictions").glob("*_unrelaxed.pdb"), None) or next(rd.glob("*_unrelaxed.pdb"))
    p = proteins[r["target"]]
    pred_seq, pred_xyz = load_ca(pred)
    ref_seq, ref_xyz = load_ca(RECIPE / p["reference"], "A")
    ip, ir, _ = match_residues(pred_seq, ref_seq)
    plddt = np.load(rd / "confidence.npz")["plddt"][ip]
    lddt = per_residue_lddt(pred_xyz[ip], ref_xyz[ir])
    for k in range(len(ip)):
        residues.append({"target": r["target"], "depth": r["depth"], "residue": int(ip[k]) + 1,
                         "plddt": round(float(plddt[k]), 2), "lddt_ca": round(float(lddt[k]), 3)})
    confident = plddt >= 70
    conf.append({"target": r["target"], "depth": r["depth"], "n_residues": len(ip),
                 "spearman_plddt_lddt": round(float(spearmanr(plddt, lddt)[0]), 3),
                 "frac_confident": round(float(confident.mean()), 3),
                 "frac_confident_and_accurate": round(float((lddt[confident] >= 0.7).mean()), 3)
                 if confident.any() else "",
                 "frac_unconfident_and_inaccurate": round(float((lddt[~confident] < 0.7).mean()), 3)
                 if (~confident).any() else ""})
write_csv("residues.csv", residues, list(residues[0]))
write_csv("residue_confidence.csv", conf, list(conf[0]))
allp = np.array([x["plddt"] for x in residues])
alll = np.array([x["lddt_ca"] for x in residues])
print(f"  pooled per-residue Spearman(pLDDT, lDDT) = {spearmanr(allp, alll)[0]:.3f} over {len(allp)} residues")
run_level = [r for r in rows if r["run"] == PRIMARY or r["depth"] == "full"]
print("  run-level Spearman(mean pLDDT, TM-score) = "
      f"{spearmanr([float(r['mean_plddt']) for r in run_level], [float(r['tm_score']) for r in run_level])[0]:.3f}"
      f" over {len(run_level)} runs")

# ------------------------------------------------------- gated workflow
# Policy: predict with the first N sequences per file; keep the prediction if
# mean pLDDT >= P and pTM >= Q, otherwise run the full alignment search.
gated = []
for shallow in ["8", "32"]:
    for p_cut, q_cut in [(80, 0.0), (80, 0.75), (85, 0.75)]:
        for t in targets:
            s, f = by_key[(PRIMARY, t, shallow)], next(r for r in rows if r["target"] == t and r["depth"] == "full")
            accept = float(s["mean_plddt"]) >= p_cut and float(s["ptm"]) >= q_cut
            chosen = s if accept else f
            gated.append({"shallow_depth": shallow, "plddt_cut": p_cut, "ptm_cut": q_cut, "target": t,
                          "accepted_shallow": accept, "tm_score": chosen["tm_score"],
                          "tm_score_full": f["tm_score"],
                          "tm_loss": round(float(f["tm_score"]) - float(chosen["tm_score"]), 3)})
write_csv("gated_workflow.csv", gated, list(gated[0]))
