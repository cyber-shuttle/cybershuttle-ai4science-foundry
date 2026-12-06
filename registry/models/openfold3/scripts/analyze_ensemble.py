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

Crystal comparison (runs when 5FDR.pdb is present next to this script):
- The official MCL1 example is the 5FDR protein: the query's residues
  2-156 match the crystal's resolved 171-325 exactly (155/155, found by
  sequence alignment, not hardcoded). For every prediction the protein
  C-alpha RMSD to the crystal is computed under the best of the 24 chain
  assignments (prot_rmsd_crystal), together with the superposition-free
  intra-chain lDDT-C-alpha averaged over the four chains (lddt_ca_crystal).
- All 20 predictions are measured against the crystal: there is no
  by-definition point, unlike the internal-consistency reference.
- NO ligand comparison to 5FDR is possible and none is attempted: the
  example's ligands are three ATPs (F/G/H) and a 12-heavy-atom tropane
  acetate (Z), while 5FDR's ligand 5X3 is a 44-atom sulfonamide with S
  and Cl. Different molecules, no shared binding pose to compare.
"""
import json, csv, glob, os, sys, itertools
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs", "mcl1")
LIGAND_CHAINS = "FGHZ"      # F,G,H = ATP, Z = small-molecule inhibitor (MCL1 example)
PERMUTE_CHAINS = "ABCD"     # the 4 identical MCL1 copies of the official example
CRYSTAL = os.path.join(ROOT, "5FDR.pdb")   # optional; enables the crystal comparison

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

THREE2ONE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
             'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
             'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def parse_ca_sequence(path, chain):
    """CA residue numbers and 1-letter sequence of one chain, in file order."""
    resnums, seq, seen = [], [], set()
    for line in open(path):
        if line.startswith("ATOM") and line[21] == chain and line[12:16].strip() == "CA":
            rn = int(line[22:26])
            if rn not in seen:
                seen.add(rn)
                resnums.append(rn)
                seq.append(THREE2ONE.get(line[17:20].strip(), "X"))
    return resnums, "".join(seq)

def crystal_residue_mapping(pred_path, cry_path, chain="A"):
    """Best-offset alignment of the crystal's resolved CA sequence against the
    prediction's; returns {pred_resnum: cry_resnum}. The two chains are the
    same protein (exact 155/155 match for the MCL1 example), so an offset
    search is sufficient; the offset is found, never assumed.
    """
    p_nums, p_seq = parse_ca_sequence(pred_path, chain)
    c_nums, c_seq = parse_ca_sequence(cry_path, chain)
    if not c_seq or len(c_seq) > len(p_seq):
        return {}
    best_off, best_m = 0, -1
    for off in range(len(p_seq) - len(c_seq) + 1):
        m = sum(1 for i, ch in enumerate(c_seq) if p_seq[off + i] == ch)
        if m > best_m:
            best_off, best_m = off, m
    return {p_nums[best_off + i]: c_nums[i]
            for i in range(len(c_seq)) if p_seq[best_off + i] == c_seq[i]}

def crystal_protein_rmsd(ca_pred, ca_cry, mapping, assignment):
    """Protein CA RMSD to the crystal under one chain assignment.
    assignment[i] is the prediction chain matched to PERMUTE_CHAINS[i] of the
    crystal. Returns (rmsd, transform).
    """
    P, Q = [], []
    for i, c_cry in enumerate(PERMUTE_CHAINS):
        c_pred = assignment[i]
        for pr, cr in mapping.items():
            if (c_cry, cr) in ca_cry and (c_pred, pr) in ca_pred:
                P.append(ca_cry[(c_cry, cr)][0]); Q.append(ca_pred[(c_pred, pr)][0])
    if len(P) < 50:
        return np.nan, None
    rmsd, R, qc, pc = kabsch(np.array(P), np.array(Q))
    return rmsd, (R, qc, pc)

def lddt_ca(P, Q, cutoff=15.0):
    """Superposition-free intra-chain lDDT-C-alpha between matched CA sets.
    P is the reference (crystal), Q the model, both (n,3) matched 1:1.
    """
    dP = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    dQ = np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=-1)
    iu = np.triu_indices(len(P), k=1)
    sel = dP[iu] < cutoff
    if not sel.any():
        return np.nan
    diff = np.abs(dQ[iu][sel] - dP[iu][sel])
    return float(np.mean([(diff < t).mean() for t in (0.5, 1.0, 2.0, 4.0)]))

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
            "prot_rmsd_crystal": np.nan, "lddt_ca_crystal": np.nan,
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

    # ---- crystal comparison vs 5FDR (external reference; all 20 measured) ----
    have_crystal = os.path.exists(CRYSTAL)
    if have_crystal:
        cry_ca, _ = parse_pdb(CRYSTAL)
        mapping = crystal_residue_mapping(metrics[0][0], CRYSTAL, chain="A")
        if len(mapping) < 50:
            have_crystal = False
            print(f"WARNING: could not align {CRYSTAL} to the predictions, "
                  "crystal comparison skipped")
    if have_crystal:
        for p, rec in metrics:
            ca, _ = parse_pdb(p)
            best_rmsd, best_assign = np.inf, None
            for assignment in itertools.permutations(PERMUTE_CHAINS):
                v, _tr = crystal_protein_rmsd(ca, cry_ca, mapping, assignment)
                if np.isfinite(v) and v < best_rmsd:
                    best_rmsd, best_assign = v, assignment
            if best_assign is None:
                continue
            rec["prot_rmsd_crystal"] = round(float(best_rmsd), 3)
            lddts = []
            for i, c_cry in enumerate(PERMUTE_CHAINS):
                c_pred = best_assign[i]
                prs = [pr for pr, cr in mapping.items()
                       if (c_cry, cr) in cry_ca and (c_pred, pr) in ca]
                if len(prs) < 20:
                    continue
                P = np.array([cry_ca[(c_cry, mapping[pr])][0] for pr in prs])
                Q = np.array([ca[(c_pred, pr)][0] for pr in prs])
                lddts.append(lddt_ca(P, Q))
            if lddts:
                rec["lddt_ca_crystal"] = round(float(np.mean(lddts)), 4)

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
    if have_crystal:
        cry = [r for r in rows if np.isfinite(r.get("prot_rmsd_crystal", np.nan))]
        print("-"*74)
        print("crystal comparison vs 5FDR (protein only; the example's ATP and")
        print("tropane ligands are NOT 5FDR's 5X3, so no ligand pose is compared):")
        if cry:
            pr = np.array([r["prot_rmsd_crystal"] for r in cry])
            ld = np.array([r["lddt_ca_crystal"] for r in cry
                           if np.isfinite(r["lddt_ca_crystal"])])
            print(f"protein CA RMSD to crystal (best of 24 assignments): "
                  f"median {np.median(pr):.2f} A, range {pr.min():.2f}-{pr.max():.2f} A, n={len(cry)}")
            if len(ld):
                print(f"intra-chain lDDT-CA vs crystal: "
                      f"median {np.median(ld):.3f}, range {ld.min():.3f}-{ld.max():.3f}")
            if len(cry) >= 3:
                c1 = np.corrcoef([r["sample_ranking_score"] for r in cry], pr)[0,1]
                print(f"corr(sample_ranking_score, protein RMSD to crystal) = {c1:+.3f}")
                if len(ld) == len(cry):
                    c2 = np.corrcoef([r["sample_ranking_score"] for r in cry], ld)[0,1]
                    print(f"corr(sample_ranking_score, lDDT-CA vs crystal)    = {c2:+.3f}")
    print("Wrote mcl1_ensemble_metrics.csv / .json")

if __name__ == "__main__":
    main()
