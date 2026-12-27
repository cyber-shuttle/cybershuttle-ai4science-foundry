#!/usr/bin/env python3
"""
Analyze the OpenFold3 mini-benchmark (ubiquitin, pdb_7L39, mcl1_single).

The targets, references and success criteria are PRE-REGISTERED in
miniset_preregistration.md (committed before the job was submitted); this
script only measures and reports against them.

For every prediction (3 queries x 5 diffusion samples):
  - protein C-alpha RMSD to the reference (Kabsch, alignment-matched) and
    the superposition-free intra-chain lDDT-C-alpha
  - for pdb_7L39, the toluene (prediction chain X) RMSD to the crystal MBN
    (altlocs A and C), ring-symmetry-corrected by optimal atom permutation
    (7 atoms, brute force), after the protein superposition

Reference alignments: exact for ubiquitin (1UBQ), offset for mcl1_single
(5FDR, 155/155), Needleman-Wunsch for pdb_7L39 (the crystal resolves 189
residues of the construct, the query is the canonical 164-residue lysozyme).
The alignment is computed, never assumed.
"""
import json, csv, glob, os, sys, itertools
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs_miniset")
sys.path.insert(0, ROOT)
from analyze_ensemble import parse_pdb, kabsch, lddt_ca, parse_ca_sequence

REFS = {"ubiquitin": "1UBQ.pdb", "pdb_7L39": "7L39.pdb", "mcl1_single": "5FDR.pdb"}
LIGAND = {"pdb_7L39": ("X", "MBN")}     # prediction chain, crystal residue name
# Thresholds per pre-registration amendment 2 (2026-12-06, committed before
# the run): MSA-free mode with a measured 4-copy MSA-free baseline.
CRITERIA = {
    "completion": ("15/15 predictions, 0 failed queries", 15),
    "lddt_top": 0.60,                   # per target; PASS needs 2 of 3 targets
    "ligand_rmsd_top": 10.0,            # pdb_7L39, top-ranked, Angstrom
    "mcl1_single_lddt_top": 0.60,       # within 0.05 of the MSA-free 4-copy median 0.652
}

def nw_pairs(a, b, match=2, mismatch=-1, gap=-2):
    """Needleman-Wunsch; returns matched index pairs [(i_ref, i_pred), ...]."""
    n, m = len(a), len(b)
    F = np.zeros((n + 1, m + 1), dtype=int)
    F[:, 0] = np.arange(n + 1) * gap
    F[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = F[i-1, j-1] + (match if a[i-1] == b[j-1] else mismatch)
            F[i, j] = max(d, F[i-1, j] + gap, F[i, j-1] + gap)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        d = F[i-1, j-1] + (match if a[i-1] == b[j-1] else mismatch)
        if F[i, j] == d:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif F[i, j] == F[i-1, j] + gap:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]

def crystal_ligand_atoms(path, resname):
    """Crystal ligand coordinates per altloc: {altloc: (n,3) array}."""
    out = {}
    for line in open(path):
        if line.startswith("HETATM") and line[17:20].strip() == resname:
            alt = line[16]
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            out.setdefault(alt, []).append(xyz)
    return {k: np.array(v) for k, v in out.items()}

def perm_rmsd(P, Q):
    """RMSD between two equal-size coordinate sets under the best atom
    permutation (brute force; ligands here have <= 12 atoms)."""
    best = np.inf
    n = len(P)
    for perm in itertools.permutations(range(n)):
        d = np.sqrt(np.mean(np.sum((P - Q[list(perm)])**2, axis=1)))
        if d < best:
            best = d
    return best

def main():
    rows = []
    for query in REFS:
        ref_path = os.path.join(ROOT, REFS[query])
        ref_ca, _ = parse_pdb(ref_path)
        ref_nums, ref_seq = parse_ca_sequence(ref_path, "A")
        for p in sorted(glob.glob(os.path.join(OUT, query, "seed_*", f"{query}_seed_*_sample_*_model.pdb"))):
            name = os.path.basename(p).replace("_model.pdb", "")
            agg = p.replace("_model.pdb", "_confidences_aggregated.json")
            with open(agg) as fh:
                a = json.load(fh)
            ca, atoms = parse_pdb(p)
            pred_nums, pred_seq = parse_ca_sequence(p, "A")
            pairs = nw_pairs(ref_seq, pred_seq)
            P = np.array([ref_ca[("A", ref_nums[i])][0] for i, _ in pairs
                          if ("A", ref_nums[i]) in ref_ca])
            Q = np.array([ca[("A", pred_nums[j])][0] for _, j in pairs
                          if ("A", pred_nums[j]) in ca])
            assert len(P) == len(Q) and len(P) >= 50, f"{name}: bad alignment ({len(P)})"
            rmsd, R, qc, pc = kabsch(P, Q)
            ld = lddt_ca(P, Q)
            rec = {"id": name, "query": query,
                   "sample_ranking_score": a["sample_ranking_score"],
                   "avg_plddt": a["avg_plddt"], "ptm": a["ptm"], "iptm": a["iptm"],
                   "n_matched_ca": len(P),
                   "prot_rmsd_ref": round(float(rmsd), 3),
                   "lddt_ca_ref": round(float(ld), 4),
                   "lig_rmsd_ref": np.nan}
            if query in LIGAND:
                pred_ch, resname = LIGAND[query]
                pl = np.array([c for (ch, r, nm), c in atoms.items() if ch == pred_ch])
                best = np.inf
                for alt, cl in crystal_ligand_atoms(ref_path, resname).items():
                    if len(cl) != len(pl):
                        continue
                    plt = (pl - qc) @ R + pc
                    best = min(best, perm_rmsd(cl, plt))
                rec["lig_rmsd_ref"] = round(float(best), 3) if np.isfinite(best) else np.nan
            rows.append(rec)

    if not rows:
        sys.exit(f"no predictions found under {OUT}")
    rows.sort(key=lambda r: -r["sample_ranking_score"])
    with open(os.path.join(ROOT, "miniset_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("=" * 78)
    print(f"mini-benchmark: {len(rows)} predictions, 3 queries (pre-registered criteria)")
    print("=" * 78)
    for q in REFS:
        qr = [r for r in rows if r["query"] == q]
        top = qr[0]
        print(f"\n--- {q} (reference {REFS[q]}), {len(qr)} predictions")
        for r in qr:
            lig = f"  ligRMSD {r['lig_rmsd_ref']:6.2f}" if np.isfinite(r["lig_rmsd_ref"]) else ""
            print(f"  {r['id']:34s} rank {r['sample_ranking_score']:.3f}  plddt {r['avg_plddt']:5.1f}"
                  f"  protRMSD {r['prot_rmsd_ref']:6.2f}  lDDT {r['lddt_ca_ref']:.3f}{lig}")
        ok = top["lddt_ca_ref"] >= CRITERIA["lddt_top"]
        print(f"  criterion lDDT(top) >= {CRITERIA['lddt_top']}: {top['lddt_ca_ref']:.3f} -> "
              f"{'PASS' if ok else 'FAIL'}")
        if q in LIGAND:
            ok = top["lig_rmsd_ref"] < CRITERIA["ligand_rmsd_top"]
            print(f"  criterion ligand RMSD(top) < {CRITERIA['ligand_rmsd_top']} A: "
                  f"{top['lig_rmsd_ref']:.2f} -> {'PASS' if ok else 'FAIL'}")
        if q == "mcl1_single":
            ok = top["lddt_ca_ref"] >= CRITERIA["mcl1_single_lddt_top"]
            print(f"  criterion lDDT(top) >= {CRITERIA['mcl1_single_lddt_top']} "
                  f"(within 0.05 of the MSA-free 4-copy median 0.652): {'PASS' if ok else 'FAIL'}")
    n_ok = len(rows)
    n_targets_pass = sum(1 for q in REFS
                         if [r for r in rows if r["query"] == q][0]["lddt_ca_ref"] >= CRITERIA["lddt_top"])
    print(f"\ncriterion completion 15/15: {n_ok}/15 -> {'PASS' if n_ok == 15 else 'FAIL'}")
    print(f"criterion protein accuracy (lDDT >= 0.60 for 2 of 3 targets): "
          f"{n_targets_pass} of 3 -> {'PASS' if n_targets_pass >= 2 else 'FAIL'}")
    print("criterion walltime <= 90 min: check sacct for the job")
    print("Wrote miniset_metrics.csv")

if __name__ == "__main__":
    main()
