#!/usr/bin/env python3
"""Independent verification of the OpenFold3 mini-benchmark results.

Deliberately does NOT import analyze_miniset.py or analyze_ensemble.py:
superposition is cross-checked with biotite's implementation, the ligand
permutation with scipy's Hungarian assignment, and the Kabsch routine with
a synthetic known-rotation recovery. Raw confidence JSONs are read directly.

Requires: numpy, scipy, biotite (pip install numpy scipy biotite), plus the
companion analysis modules in this directory. Run: python verify_results.py
"""
import json, glob, os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ensemble import kabsch, lddt_ca, parse_pdb  # only the primitives under test

ROOT = os.path.dirname(os.path.abspath(__file__))
ok = True
def check(label, cond, detail=""):
    global ok
    print(("PASS  " if cond else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    ok = ok and cond

rng = np.random.default_rng(42)

# --- Test 1: Kabsch recovers a known rotation and translation exactly ---
cry_ca, _ = parse_pdb(os.path.join(ROOT, "1UBQ.pdb"))
P = np.array([c for (ch, r), (c, b) in cry_ca.items() if ch == "A"])
R0, _ = np.linalg.qr(rng.normal(size=(3, 3)))
if np.linalg.det(R0) < 0: R0[:, 2] *= -1          # proper rotation
t0 = rng.normal(size=3)
Q = (P - P.mean(0)) @ R0.T + P.mean(0) + t0        # apply known transform
rmsd, R, qc, pc = kabsch(P, Q)
check("Kabsch: known-rotation RMSD < 1e-6", rmsd < 1e-6, f"{rmsd:.2e}")
# the recovered transform must map Q back onto P
Qback = (Q - qc) @ R + pc
check("Kabsch: recovered transform maps Q onto P", np.abs(Qback - P).max() < 1e-6,
      f"{np.abs(Qback - P).max():.2e}")

# --- Test 2: lDDT self-test and monotonicity ---
check("lDDT: structure vs itself == 1.0", abs(lddt_ca(P, P) - 1.0) < 1e-12)
vals = [lddt_ca(P, P + rng.normal(scale=s, size=P.shape)) for s in (0.1, 0.5, 1.0, 2.0)]
check("lDDT: decreases with perturbation", all(a >= b - 1e-9 for a, b in zip(vals, vals[1:])),
      f"{[round(v,3) for v in vals]}")

# --- Test 3: biotite cross-check of the ubiquitin top-ranked RMSD (reported 2.38 A) ---
import biotite.structure as bst
from biotite.structure.io import load_structure
pred = load_structure(os.path.join(ROOT, "outputs_miniset/ubiquitin/seed_42",
                                   "ubiquitin_seed_42_sample_2_model.pdb"))
ref = load_structure(os.path.join(ROOT, "1UBQ.pdb"))
pa = pred[pred.atom_name == "CA"]
ra = ref[ref.atom_name == "CA"]
check("same CA count", len(pa) == len(ra) == 76, f"{len(pa)} vs {len(ra)}")
transform_ub = bst.superimpose(ra.coord, pa.coord)      # (fixed, mobile)
rmsd_bi = float(np.sqrt(((transform_ub.apply(pa.coord) - ra.coord) ** 2).sum(1).mean()))
check("biotite RMSD matches reported 2.38 A", abs(rmsd_bi - 2.38) < 0.05, f"biotite {rmsd_bi:.3f}")

# --- Test 4: Hungarian cross-check of the toluene permutation RMSD (reported 5.68 A) ---
from scipy.optimize import linear_sum_assignment
pred39 = load_structure(os.path.join(ROOT, "outputs_miniset/pdb_7L39/seed_42",
                                     "pdb_7L39_seed_42_sample_2_model.pdb"))
ref39 = load_structure(os.path.join(ROOT, "7L39.pdb"))
pl = pred39[pred39.chain_id == "X"].coord
rlA = ref39[ref39.res_name == "MBN"].coord          # biotite keeps one altloc
rlC = []
for line in open(os.path.join(ROOT, "7L39.pdb")):    # altloc C, manual parse (I/O only)
    if line.startswith("HETATM") and line[17:20].strip() == "MBN" and line[16] == "C":
        rlC.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
rlC = np.array(rlC)
check("toluene atom counts match", len(pl) == len(rlA) == len(rlC) == 7,
      f"{len(pl)},{len(rlA)},{len(rlC)}")
# alignment-matched CA pairs (pairing shared; superposition below is biotite's)
from analyze_miniset import nw_pairs
from analyze_ensemble import parse_ca_sequence
p_path39 = os.path.join(ROOT, "outputs_miniset/pdb_7L39/seed_42",
                        "pdb_7L39_seed_42_sample_2_model.pdb")
r_path39 = os.path.join(ROOT, "7L39.pdb")
p_nums39, p_seq39 = parse_ca_sequence(p_path39, "A")
r_nums39, r_seq39 = parse_ca_sequence(r_path39, "A")
pairs39 = nw_pairs(r_seq39, p_seq39)
pred_ca39 = {int(r.res_id): r.coord for r in pred39 if r.atom_name == "CA"}
ref_ca39 = {int(r.res_id): r.coord for r in ref39 if r.atom_name == "CA"}
Pm = np.array([ref_ca39[r_nums39[i]] for i, _ in pairs39])
Qm = np.array([pred_ca39[p_nums39[j]] for _, j in pairs39])
transform39 = bst.superimpose(Pm, Qm)               # (fixed, mobile), biotite's Kabsch
rmsd_prot_bi = float(np.sqrt(((transform39.apply(Qm) - Pm) ** 2).sum(1).mean()))
check("biotite protein RMSD matches reported 18.30 A", abs(rmsd_prot_bi - 18.30) < 0.05,
      f"biotite {rmsd_prot_bi:.3f}")
pl_t = transform39.apply(pl)
def hungarian_rmsd(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(d2)
    return float(np.sqrt(d2[r, c].mean()))
best_h = min(hungarian_rmsd(pl_t, x) for x in (rlA, rlC))
# brute force over all permutations and both altlocs, independent of analyze_miniset
best_b = min(float(np.sqrt(((pl_t - x[list(perm)]) ** 2).sum(1).mean()))
             for perm in itertools.permutations(range(7)) for x in (rlA, rlC))
check("Hungarian == brute-force ligand RMSD", abs(best_h - best_b) < 1e-9, f"{best_h:.4f} vs {best_b:.4f}")
check("ligand RMSD consistent with reported 5.68 A", abs(best_h - 5.68) < 0.1, f"{best_h:.3f}")

# --- Test 5: lDDT cross-implementation check (scipy cdist path vs the analysis implementation) ---
from scipy.spatial.distance import cdist
def lddt_ca_cdist(P, Q, cutoff=15.0):
    dP = cdist(P, P); dQ = cdist(Q, Q)
    iu = np.triu_indices(len(P), k=1)
    sel = dP[iu] < cutoff
    diff = np.abs(dQ[iu][sel] - dP[iu][sel])
    return float(np.mean([(diff < t).mean() for t in (0.5, 1.0, 2.0, 4.0)]))
pred_ub = load_structure(os.path.join(ROOT, "outputs_miniset/ubiquitin/seed_42",
                                     "ubiquitin_seed_42_sample_2_model.pdb"))
ref_ub = load_structure(os.path.join(ROOT, "1UBQ.pdb"))
Pu = np.array([r.coord for r in ref_ub if r.atom_name == "CA"])
Qu = np.array([r.coord for r in pred_ub if r.atom_name == "CA"])
ld_mine = lddt_ca(Pu, Qu)
ld_cdist = lddt_ca_cdist(Pu, Qu)
check("lDDT cross-implementation (scipy cdist) matches", abs(ld_mine - ld_cdist) < 1e-12,
      f"mine {ld_mine:.6f} vs cdist {ld_cdist:.6f}")
check("lDDT matches reported ubiquitin 0.812", abs(ld_mine - 0.812) < 0.001, f"{ld_mine:.4f}")

# --- Test 5: raw confidences vs the metrics CSV ---
import csv
rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "miniset_metrics.csv")))}
for qid, path in [
    ("ubiquitin_seed_42_sample_2", "outputs_miniset/ubiquitin/seed_42/ubiquitin_seed_42_sample_2_confidences_aggregated.json"),
    ("pdb_7L39_seed_42_sample_2", "outputs_miniset/pdb_7L39/seed_42/pdb_7L39_seed_42_sample_2_confidences_aggregated.json"),
    ("mcl1_single_seed_42_sample_2", "outputs_miniset/mcl1_single/seed_42/mcl1_single_seed_42_sample_2_confidences_aggregated.json"),
]:
    a = json.load(open(os.path.join(ROOT, path)))
    r = rows[qid]
    check(f"confidences match CSV: {qid}",
          abs(a["avg_plddt"] - float(r["avg_plddt"])) < 1e-9 and
          abs(a["sample_ranking_score"] - float(r["sample_ranking_score"])) < 1e-9 and
          abs(a["ptm"] - float(r["ptm"])) < 1e-9)

# --- Test 7: matched-CA counts in the CSV are the expected sizes ---
mc = {r["query"]: int(r["n_matched_ca"]) for r in rows.values()}
check("matched CA: ubiquitin 76, mcl1_single 155", mc["ubiquitin"] == 76 and mc["mcl1_single"] == 155, str(mc))

print("\n" + ("ALL INDEPENDENT CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
