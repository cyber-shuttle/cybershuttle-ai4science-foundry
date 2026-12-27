#!/usr/bin/env python3
"""Score every prediction in a run against its RCSB structure.

Writes into the run directory:
  summary.csv            one row per prediction and reference
  per_residue.csv        per-residue pLDDT and CA error (after superposition)
  summary.md             the tables below, MSA vs single-sequence deltas,
                         MSA depth curve, per-residue pLDDT vs error, correlations
  plddt_vs_rmsd.svg      mean pLDDT against CA RMSD (runs with a full MSA only)

Conditions are the subfolders of the run directory: example, msa, single and
d<N> (MSA cut to N sequences by subsample_msa.py).

usage: python summarize.py results/run-<job id> [--aln-root DIR]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

POC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(POC_DIR))
from compare_ca_rmsd import align, ca_residues, rmsd_after_superposition  # noqa: E402

PRESET = "model_3_ptm"
CONDITION_LABELS = {
    "example": "OpenFold example MSA",
    "msa": "ColabFold MSA",
    "single": "single sequence",
}
COLORS = {"example": "#1f77b4", "msa": "#2ca02c", "single": "#d62728"}
PLDDT_BINS = [(90, 101, ">= 90"), (70, 90, "70-90"), (50, 70, "50-70"), (0, 50, "< 50")]


def label(cond):
    if cond in CONDITION_LABELS:
        return CONDITION_LABELS[cond]
    return f"MSA cut to {cond[1:]}" if cond.startswith("d") and cond[1:].isdigit() else cond


def condition_order(run_dir):
    found = [p.name for p in run_dir.iterdir() if (p / "predictions").is_dir()]
    fixed = [c for c in CONDITION_LABELS if c in found]
    depths = sorted((c for c in found if c.startswith("d") and c[1:].isdigit()), key=lambda c: int(c[1:]))
    return fixed + depths + sorted(set(found) - set(fixed) - set(depths))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def read_targets():
    targets = {}
    for line in (POC_DIR / "targets.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tid, pdb, chain, extra = (line.split("\t") + ["-"] * 4)[:4]
        refs = [(pdb, chain)]
        if extra.strip() not in ("", "-"):
            refs += [tuple(x.split(":")) for x in extra.split(",")]
        targets[tid] = refs
    return targets


def kabsch(mobile, target):
    """Rotation and translation that move mobile onto target (least squares)."""
    mc, tc = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, tc - mc @ rot


def tm_score(mobile, target, length):
    """TM-score for a fixed residue pairing, normalised by the reference length.

    Uses the TM-score search heuristic (fragment seeds, then iterative
    refinement on close residues). It can only find superpositions, so the value
    is a lower bound of the exact TM-score and is usually within 0.01 of it.
    """
    n = len(mobile)
    d0 = max(0.5, 1.24 * (max(length, 19) - 15) ** (1.0 / 3.0) - 1.8)
    d_search = min(max(d0, 4.5), 8.0)
    best = 0.0
    frag = n
    while frag >= 4:
        step = max(1, frag // 2)
        for start in range(0, n - frag + 1, step):
            idx = np.arange(start, start + frag)
            for _ in range(20):
                rot, shift = kabsch(mobile[idx], target[idx])
                dist = np.linalg.norm(mobile @ rot + shift - target, axis=1)
                best = max(best, float(np.sum(1.0 / (1.0 + (dist / d0) ** 2)) / length))
                cut = d_search
                new = np.where(dist < cut)[0]
                while len(new) < 3 and cut < 20:
                    cut += 0.5
                    new = np.where(dist < cut)[0]
                if len(new) < 3 or np.array_equal(new, idx):
                    break
                idx = new
        frag //= 2
    return best


def score(pred_path, ref_path, ref_chain):
    predicted = ca_residues(pred_path, "A")
    reference = ca_residues(ref_path, ref_chain)
    pairs = align("".join(r[0] for r in predicted), "".join(r[0] for r in reference))
    matching = [(i, j) for i, j in pairs if predicted[i][0] == reference[j][0]]
    p = np.array([predicted[i][1] for i, _ in matching])
    r = np.array([reference[j][1] for _, j in matching])
    rot, shift = kabsch(p, r)
    per_residue = np.linalg.norm(p @ rot + shift - r, axis=1)
    return {
        "pred_index": [i for i, _ in matching],
        "ca_error": per_residue,
        "pred_residues": len(predicted),
        "ref_residues": len(reference),
        "matched": len(matching),
        "identity": len(matching) / len(pairs),
        "ca_rmsd": float(rmsd_after_superposition(p, r)),
        "tm_score": tm_score(p, r, len(reference)),
    }


def mean_plddt(pred_path):
    atoms, ca = [], []
    for line in pred_path.read_text().splitlines():
        if line.startswith("ATOM  "):
            value = float(line[60:66])
            atoms.append(value)
            if line[12:16].strip() == "CA":
                ca.append(value)
    return float(np.mean(atoms)), ca


def msa_depth(aln_dir):
    """Sequences in the MSA files of one target (before OpenFold removes duplicates)."""
    if aln_dir is None or not aln_dir.is_dir():
        return ""
    total = 0
    for f in aln_dir.iterdir():
        if f.suffix == ".a3m":
            total += sum(1 for line in f.open() if line.startswith(">"))
        elif f.suffix == ".sto":
            names = {line.split()[0] for line in f.open()
                     if line.strip() and not line.startswith(("#", "//"))}
            total += len(names)
    return total


def rank(values):
    order = np.argsort(values)
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    return ranks


def correlations(rows):
    x = np.array([r["mean_plddt"] for r in rows])
    y = np.array([r["ca_rmsd"] for r in rows])
    if len(rows) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(rank(x), rank(y))[0, 1])


def svg_plot(rows, path):
    """Two panels: every prediction, and a zoom on the predictions that have an MSA."""
    w, h, top, bottom = 1120, 470, 50, 60
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="white"/>']

    def panel(sub, left, right, x0, x1, y0, y1, xstep, ystep, title, mark70, labels):
        px = lambda v: left + (v - x0) / (x1 - x0) * (right - left)
        py = lambda v: h - bottom - (v - y0) / (y1 - y0) * (h - top - bottom)
        out.append(f'<text x="{(left+right)/2}" y="{top-22}" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>')
        out.append(f'<line x1="{left}" y1="{h-bottom}" x2="{right}" y2="{h-bottom}" stroke="black"/>')
        out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h-bottom}" stroke="black"/>')
        t = x0
        while t <= x1 + 1e-9:
            out.append(f'<text x="{px(t):.1f}" y="{h-bottom+18}" text-anchor="middle">{t:g}</text>')
            t += xstep
        t = y0
        while t <= y1 + 1e-9:
            out.append(f'<text x="{left-8}" y="{py(t)+4:.1f}" text-anchor="end">{t:g}</text>')
            out.append(f'<line x1="{left}" y1="{py(t):.1f}" x2="{right}" y2="{py(t):.1f}" stroke="#ddd"/>')
            t += ystep
        if mark70:
            out.append(f'<line x1="{px(70):.1f}" y1="{top}" x2="{px(70):.1f}" y2="{h-bottom}" stroke="#999" stroke-dasharray="4 3"/>')
            out.append(f'<text x="{px(70)+4:.1f}" y="{top+12}" font-size="10" fill="#555">pLDDT 70</text>')
        out.append(f'<text x="{(left+right)/2}" y="{h-15}" text-anchor="middle">mean pLDDT</text>')
        # one marker per target and condition; labels are only written where they do not collide
        placed = {}
        for r in sub:
            x, y = px(r["mean_plddt"]), py(r["ca_rmsd"])
            c = COLORS.get(r["condition"], "black")
            if r["condition"] == "example":
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="none" stroke="{c}" stroke-width="2.5"/>')
            else:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{c}"/>')
            if labels and r["condition"] != "example":
                key = r["target"]
                placed[key] = placed.get(key, 0) + 1
                name = r["target"] + (" (example and msa)" if r["target"] == "6KWC_A" and r["condition"] == "msa" else "")
                out.append(f'<text x="{x+12:.1f}" y="{y+4:.1f}" font-size="11">{name}</text>')

    sub_all = rows
    sub_msa = [r for r in rows if r["condition"] != "single"]
    panel(sub_all, 70, 440, 30.0, 100.0, 0.0, max(25.0, max(r["ca_rmsd"] for r in rows) * 1.1 // 5 * 5 + 5),
          10.0, 5.0, "all predictions", True, False)
    panel(sub_msa, 590, 840, 92.0, 98.0, 0.0, 2.5, 1.0, 0.5, "predictions with an MSA (zoom)", False, True)
    out.append(f'<text x="22" y="{(top+h-bottom)/2}" text-anchor="middle" transform="rotate(-90 22 {(top+h-bottom)/2})">CA RMSD to RCSB (Å)</text>')
    for k, (cond, label) in enumerate(CONDITION_LABELS.items()):
        y = top + 10 + 22 * k
        if cond == "example":
            out.append(f'<circle cx="868" cy="{y}" r="8" fill="none" stroke="{COLORS[cond]}" stroke-width="2.5"/>')
        else:
            out.append(f'<circle cx="868" cy="{y}" r="5" fill="{COLORS[cond]}"/>')
        out.append(f'<text x="882" y="{y+4}" font-size="11">{label}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--aln-root", type=Path, default=None,
                        help="alignment directories used by run_poc.sh, to report MSA depth")
    args = parser.parse_args()

    targets = read_targets()
    ref_dir = POC_DIR / "inputs" / "reference"
    rows = []
    # Without --aln-root (rescoring a committed run), keep the MSA depths from the old summary.
    old_depth = {}
    if args.aln_root is None and (args.run_dir / "summary.csv").is_file():
        with (args.run_dir / "summary.csv").open() as handle:
            old_depth = {(r["target"], r["condition"]): r["msa_depth"] for r in csv.DictReader(handle)}
    per_res = []
    for cond in condition_order(args.run_dir):
        pred_dir = args.run_dir / cond / "predictions"
        if not pred_dir.is_dir():
            continue
        timings_file = args.run_dir / cond / "timings.json"
        timings = json.loads(timings_file.read_text()) if timings_file.is_file() else {}
        for pred in sorted(pred_dir.glob(f"*_{PRESET}_unrelaxed.pdb")):
            tid = pred.name[: -len(f"_{PRESET}_unrelaxed.pdb")]
            plddt, ca_plddt = mean_plddt(pred)
            depth = msa_depth(args.aln_root / cond / tid) if args.aln_root else old_depth.get((tid, cond), "")
            for k, (pdb, chain) in enumerate(targets.get(tid, [])):
                s = score(pred, ref_dir / f"{pdb.lower()}.pdb", chain)
                res_plddt = np.array([ca_plddt[i] for i in s["pred_index"]])
                for i, pl, err in zip(s["pred_index"], res_plddt, s["ca_error"]):
                    per_res.append({"target": tid, "condition": cond, "reference": f"{pdb}:{chain}",
                                    "primary_reference": k == 0, "residue": i + 1,
                                    "plddt": round(float(pl), 2), "ca_error": round(float(err), 3)})
                rows.append({
                    "target": tid, "condition": cond, "reference": f"{pdb}:{chain}",
                    "primary_reference": k == 0, "msa_depth": depth,
                    "mean_plddt": round(plddt, 2),
                    "frac_ca_plddt_over_70": round(float(np.mean(np.array(ca_plddt) > 70)), 3),
                    "ca_rmsd": round(s["ca_rmsd"], 3), "tm_score": round(s["tm_score"], 3),
                    "identity": round(s["identity"], 4), "matched": s["matched"],
                    "pred_residues": s["pred_residues"], "ref_residues": s["ref_residues"],
                    "residue_spearman": round(spearman(res_plddt, s["ca_error"]), 3),
                    "frac_ca_error_under_2": round(float(np.mean(s["ca_error"] < 2.0)), 3),
                    "inference_s": round(timings.get(tid, {}).get("inference", float("nan")), 1),
                    "label": f"{tid}" if k == 0 else f"{tid} vs {pdb}",
                })
    if not rows:
        raise SystemExit(f"no predictions found under {args.run_dir}")

    fields = [f for f in rows[0] if f != "label"]
    with (args.run_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (args.run_dir / "per_residue.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_res[0]))
        writer.writeheader()
        writer.writerows(per_res)

    md = [f"# proof-of-concept summary: {args.run_dir.name}", "",
          "| target | condition | reference | MSA seqs | mean pLDDT | CA pLDDT>70 | CA RMSD (Å) | TM-score | identity | matched CA | inference (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['target']} | {label(r['condition'])} | {r['reference']} | {r['msa_depth']} | "
                  f"{r['mean_plddt']:.2f} | {r['frac_ca_plddt_over_70']:.0%} | {r['ca_rmsd']:.3f} | {r['tm_score']:.3f} | "
                  f"{r['identity']:.2%} | {r['matched']}/{r['ref_residues']} | {r['inference_s']} |")

    primary = [r for r in rows if r["primary_reference"]]
    by_key = {(r["target"], r["condition"]): r for r in primary}
    md += ["", "## MSA vs single sequence", "",
           "| target | pLDDT with MSA | pLDDT single | RMSD with MSA (Å) | RMSD single (Å) |", "|---|---|---|---|---|"]
    for tid in targets:
        a, b = by_key.get((tid, "msa")), by_key.get((tid, "single"))
        if a and b:
            md.append(f"| {tid} | {a['mean_plddt']:.2f} | {b['mean_plddt']:.2f} | {a['ca_rmsd']:.3f} | {b['ca_rmsd']:.3f} |")

    depth_conds = [c for c in condition_order(args.run_dir) if c.startswith("d") and c[1:].isdigit()]
    if depth_conds:
        md += ["", "## MSA depth curve", "",
               "Mean pLDDT / CA RMSD (Å) / TM-score for each target as the MSA is cut down. "
               "Full-MSA and single-sequence numbers are in the baseline run (run-7248505).", "",
               "| target | " + " | ".join(f"{c[1:]} seqs" for c in depth_conds) + " |",
               "|---|" + "---|" * len(depth_conds)]
        for tid in targets:
            cells = []
            for c in depth_conds:
                r = by_key.get((tid, c))
                cells.append(f"{r['mean_plddt']:.1f} / {r['ca_rmsd']:.2f} / {r['tm_score']:.2f}" if r else "-")
            md.append(f"| {tid} | " + " | ".join(cells) + " |")

    md += ["", "## per-residue pLDDT vs per-residue CA error", "",
           "CA error is the distance of each residue after superposing the whole chain on the reference "
           "(the same superposition as CA RMSD), so a moved domain shows up as error on every residue in it. "
           "Primary reference only.", "",
           "| target | condition | residue Spearman rho(pLDDT, error) | residues with error < 2 Å |",
           "|---|---|---|---|"]
    for r in primary:
        md.append(f"| {r['target']} | {label(r['condition'])} | {r['residue_spearman']:.2f} | {r['frac_ca_error_under_2']:.0%} |")
    prim_res = [x for x in per_res if x["primary_reference"]]
    md += ["", "Residues pooled over all predictions in this run, by pLDDT band:", "",
           "| pLDDT band | residues | median CA error (Å) | error < 2 Å | error > 5 Å |", "|---|---|---|---|---|"]
    for lo, hi, name in PLDDT_BINS:
        errs = np.array([x["ca_error"] for x in prim_res if lo <= x["plddt"] < hi])
        if len(errs):
            md.append(f"| {name} | {len(errs)} | {np.median(errs):.2f} | {np.mean(errs < 2):.0%} | {np.mean(errs > 5):.0%} |")
        else:
            md.append(f"| {name} | 0 | - | - | - |")

    md += ["", "## does mean pLDDT track accuracy?", ""]
    corr = correlations(primary)
    if corr:
        md.append(f"Over {len(primary)} predictions (primary reference only): Pearson r(pLDDT, CA RMSD) = {corr[0]:.2f}, "
                  f"Spearman rho = {corr[1]:.2f}. Negative means higher confidence goes with lower error. "
                  f"With this few points, treat the sign and rough size as the result, not the exact value.")
    else:
        md.append("Not enough predictions to compute a correlation.")
    md += ["", "TM-score is computed for the fixed sequence pairing with the TM-score search heuristic, "
           "so it is a lower bound of the exact value. pLDDT is the atom average, the same number "
           "`scripts/validate_output.py` prints."]
    (args.run_dir / "summary.md").write_text("\n".join(md) + "\n")
    if any(r["condition"] == "msa" for r in primary):
        svg_plot(primary, args.run_dir / "plddt_vs_rmsd.svg")
    print("\n".join(md))
    print(f"\nwrote summary.csv, per_residue.csv and summary.md in {args.run_dir}")


if __name__ == "__main__":
    main()
