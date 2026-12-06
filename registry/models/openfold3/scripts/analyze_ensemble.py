#!/usr/bin/env python3
"""
Analyze the OpenFold3 MCL1 protein-ligand ensemble on SDSC Expanse.

Reads the 20 predictions (4 seeds x 5 diffusion samples) and:
  1. Aggregates confidence metrics from *_confidences_aggregated.json
  2. Ranks predictions by sample_ranking_score
  3. Evaluates ligand-pose consistency:
     - superpose each complex onto the best-ranked one using protein Ca
       (Kabsch least-squares fit)
     - compute ligand RMSD (chains F,G,H = ATP; chain Z = small molecule)
     - test whether higher confidence correlates with pose consistency
  4. Writes a summary table (CSV) + JSON + prints a short report.

Conventions:
  - The reference (top-ranked by sample_ranking_score) is kept in the table
    with RMSD 0 to itself, but it is EXCLUDED from the RMSD statistics and
    from the correlation: its zero is true by definition, not a measurement.
  - Ca atoms are matched by (chain, residue). The official MCL1 example has
    4 identical MCL1 copies (chains A-D) that permute/rearrange across
    samples, so the report also computes the protein RMSD under the best of
    the 4! = 24 chain assignments (prot_rmsd_bestperm) as a diagnostic of
    how much of the identity-matched RMSD is copy permutation.

Superposition: kabsch() returns the rotation R that maps the *centered*
moving coordinates onto the centered reference; the full transform of any
moving coordinate x is (x - qc) @ R + pc. R (never R.T) is applied to both
the protein and the ligand coordinates.
"""
import json, csv, glob, os, sys, itertools
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs", "mcl1")
LIGAND_CHAINS = "FGHZ"      # F,G,H = ATP, Z = small-molecule inhibitor (MCL1 example)
PERMUTE_CHAINS = "ABCD"     # the 4 identical MCL1 copies of the official example

def parse_pdb(path):
    """Return (ca, all_atoms) dicts keyed by (chain, resnum): coords and bfactor."""
    ca, atoms = {}, {}
    with open(path) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                chain = line[21]
                res = int(line[22:26])
                name = line[12:16].strip()
                x, y, z = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                b = float(line[60:66])
                atoms[(chain, res, name)] = np.array([x, y, z])
                if line.startswith("ATOM") and name == "CA":
                    ca[(chain, res)] = (np.array([x, y, z]), b)
    return ca, atoms

def rigid(pts):
    cen = pts.mean(axis=0)
    return pts - cen, cen

def kabsch(P, Q):
    """Least-squares superposition of moving Q onto reference P.

    Returns (rmsd, R, qc, pc). R maps centered Q onto centered P
    (Qc @ R ~= Pc), and the transform of any moving coordinate x into the
    reference frame is (x - qc) @ R + pc.
    """
    Pc, pc = rigid(P); Qc, qc = rigid(Q)
    H = Qc.T @ Pc
    V, S, Wt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1, 1, d])
    R = V @ D @ Wt
    Qr = (Qc @ R) + pc
    rmsd = np.sqrt(np.mean(np.sum((P - Qr)**2, axis=1)))
    return rmsd, R, qc, pc

def ligand_atoms(atoms):
    """Return dict chain->coords for HETATM chains."""
    lig = {}
    for (chain, res, name), c in atoms.items():
        if chain in LIGAND_CHAINS:
            lig.setdefault(chain, []).append(c)
    return {k: np.array(v) for k, v in lig.items()}

def chain_assignment_rmsd(ca, ref_ca, assignment):
    """Protein Ca RMSD when each ref chain is matched to a different moving chain.

    assignment[i] is the moving chain matched to PERMUTE_CHAINS[i] of the reference.
    """
    P, Q = [], []
    for i, c_ref in enumerate(PERMUTE_CHAINS):
        c_mov = assignment[i]
        res = sorted(set(r for (c, r) in ref_ca if c == c_ref) &
                     set(r for (c, r) in ca if c == c_mov))
        P += [ref_ca[(c_ref, r)][0] for r in res]
        Q += [ca[(c_mov, r)][0] for r in res]
    if len(P) < 10:
        return np.nan
    return kabsch(np.array(P), np.array(Q))[0]

def main():
    metrics = []
    pdb = glob.glob(os.path.join(OUT, "seed_*", "mcl1_*_model.pdb"))
    for p in sorted(pdb):
        name = os.path.basename(p).replace("_model.pdb", "")
        agg = p.replace("_model.pdb", "_confidences_aggregated.json")
        with open(agg) as fh:
            a = json.load(fh)
        ca, atoms = parse_pdb(p)
        lig = ligand_atoms(atoms)
        rec = {
            "id": name, "seed": name.split("_seed_")[1].split("_")[0],
            "sample": int(name.split("_sample_")[1]),
            "avg_plddt": a["avg_plddt"], "ptm": a["ptm"], "iptm": a["iptm"],
            "bespoke_iptm": a.get("bespoke_iptm"), "disorder": a.get("disorder", 0),
            "has_clash": a.get("has_clash", 0), "gpde": a.get("gpde", None),
            "sample_ranking_score": a["sample_ranking_score"],
            "n_lig_atoms": sum(len(v) for v in lig.values()),
            "lig_rmsd_ref": np.nan, "prot_rmsd_ref": np.nan,
            "prot_rmsd_bestperm": np.nan,
        }
        metrics.append((p, rec))

    if len(metrics) < 3:
        sys.exit(f"expected the 20-prediction ensemble under {OUT}, found {len(metrics)}")

    # Reference = best by sample_ranking_score
    metrics.sort(key=lambda x: x[1]["sample_ranking_score"], reverse=True)
    ref_path, ref_rec = metrics[0]
    ref_id = ref_rec["id"]
    ref_ca, ref_atoms = parse_pdb(ref_path)
    ref_lig = ligand_atoms(ref_atoms)
    do_perm = len(set(PERMUTE_CHAINS)) <= 5  # 4! = 24 assignments, trivial

    for p, rec in metrics:
        if rec["id"] == ref_id:
            # reference vs itself: exactly 0 by definition, kept in the table
            # but excluded from stats and the correlation
            rec["lig_rmsd_ref"] = 0.0
            rec["prot_rmsd_ref"] = 0.0
            rec["prot_rmsd_bestperm"] = 0.0
            continue
        ca, atoms = parse_pdb(p)
        lig = ligand_atoms(atoms)
        # protein superposition (Ca matched by chain+residue)
        keys = [k for k in ca if k in ref_ca]
        if len(keys) < 10: continue
        P = np.array([ref_ca[k][0] for k in keys]); Q = np.array([ca[k][0] for k in keys])
        rmsd_prot, R, qc, pc = kabsch(P, Q)
        rec["prot_rmsd_ref"] = round(rmsd_prot, 3)
        # ligand RMSD after applying the same transform, using common chains
        rmsds = []
        for ch in lig:
            if ch not in ref_lig: continue
            n = min(len(lig[ch]), len(ref_lig[ch]))
            if n < 3: continue
            Ql = (lig[ch][:n] - qc) @ R + pc
            rl = np.sqrt(np.mean(np.sum((ref_lig[ch][:n] - Ql)**2, axis=1)))
            rmsds.append(rl)
        rec["lig_rmsd_ref"] = round(float(np.mean(rmsds)), 3) if rmsds else np.nan
        # diagnostic: best of the 4! chain assignments of the identical copies
        if do_perm:
            best = np.inf
            for assignment in itertools.permutations(PERMUTE_CHAINS):
                v = chain_assignment_rmsd(ca, ref_ca, assignment)
                if np.isfinite(v) and v < best:
                    best = v
            if np.isfinite(best):
                rec["prot_rmsd_bestperm"] = round(best, 3)

    rows = [r for _, r in metrics]

    with open(os.path.join(ROOT, "mcl1_ensemble_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    with open(os.path.join(ROOT, "mcl1_ensemble_metrics.json"), "w") as fh:
        json.dump(rows, fh, indent=2)

    measured = [r for r in rows if r["id"] != ref_id and np.isfinite(r["lig_rmsd_ref"])]
    ligr = np.array([r["lig_rmsd_ref"] for r in measured])
    protr = np.array([r["prot_rmsd_ref"] for r in measured])
    print("="*74)
    print(f"OpenFold3 MCL1 ensemble: {len(rows)} predictions")
    print(f"reference (top-ranked): {ref_id}")
    print("="*74)
    print(f"{'id':38s}{'rank':>7}{'plddt':>7}{'ptm':>6}{'iptm':>6}{'ligRMSD':>9}{'protRMSD':>9}{'bestPerm':>9}")
    for r in rows:
        lr = f"{r['lig_rmsd_ref']:.2f}" if np.isfinite(r['lig_rmsd_ref']) else "  -"
        pr = f"{r['prot_rmsd_ref']:.2f}" if np.isfinite(r['prot_rmsd_ref']) else "  -"
        bp = f"{r['prot_rmsd_bestperm']:.2f}" if np.isfinite(r['prot_rmsd_bestperm']) else "  -"
        print(f"{r['id']:38s}{r['sample_ranking_score']:7.3f}{r['avg_plddt']:7.1f}{r['ptm']:6.2f}{r['iptm']:6.2f}{lr:>9}{pr:>9}{bp:>9}")
    print("-"*74)
    print(f"stats over the {len(measured)} measured predictions "
          f"(reference excluded: its RMSD to itself is 0 by definition)")
    print(f"ligand RMSD to reference:   median {np.median(ligr):.2f} A, range {ligr.min():.2f}-{ligr.max():.2f} A")
    print(f"protein Ca RMSD (identity): median {np.median(protr):.2f} A, range {protr.min():.2f}-{protr.max():.2f} A")
    if do_perm:
        bp = np.array([r["prot_rmsd_bestperm"] for r in measured if np.isfinite(r["prot_rmsd_bestperm"])])
        print(f"protein Ca RMSD (best of 24 chain assignments): median {np.median(bp):.2f} A, "
              f"range {bp.min():.2f}-{bp.max():.2f} A  <- copies permute/rearrange across samples")
    if len(measured) >= 3:
        corr = np.corrcoef([r["sample_ranking_score"] for r in measured], ligr)[0,1]
        print(f"corr(sample_ranking_score, ligand RMSD) = {corr:+.3f} over n={len(measured)} "
              f"(negative = higher confidence -> more consistent ligand pose)")
    print("Wrote mcl1_ensemble_metrics.csv / .json")

if __name__ == "__main__":
    main()
