#!/usr/bin/env python
"""Score every arm against the experimental structures, with the inference recipe's own metric code.

- lDDT-Ca, GDT-TS, Ca-RMSD: ca_metrics() imported from ../rosette2237-cameo-inference/scripts/evaluate.py
- Arms come from config/arms.tsv: the recipe's two canonical runs (reference arms msa_full and
  msa_full_templates, read from $OF_RUNS) first, then every PoC arm with an output directory in $POC_RUNS,
  sorted by name. Directories in $POC_RUNS that are not in the registry are reported and skipped.
- Writes metrics.csv in $POC_RESULTS: one row per arm x target, with pLDDT, GPU seconds and the PDB file's
  sha256. A row without scores means the prediction is missing.

Usage (CPU; after 'source scripts/config.sh && activate_env'): python scripts/score.py
"""
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from poc_common import env_path, load_arms, load_manifest, read_tsv, results_dir

COLS = ["arm", "group", "tag", "length", "lddt_ca", "gdt_ts", "rmsd_ca", "plddt", "inference_s", "pdb_sha256"]


def arm_dirs(arms, of_runs, poc_runs, log=print):
    """{arm: output directory} in scoring order (reference arms, then PoC arms present on disk, by name)."""
    out = {name: of_runs / a["inputs"] for name, a in arms.items() if a["model"] == "reference"}
    present = sorted(p for p in poc_runs.iterdir() if p.is_dir()) if poc_runs.is_dir() else []
    for p in present:
        if p.name in arms and arms[p.name]["model"] != "reference":
            out[p.name] = p
        else:
            log(f"note: {p} is not an arm in config/arms.tsv; skipped")
    for name, a in arms.items():
        if a["model"] != "reference" and name not in out:
            log(f"note: arm {name} has no output directory in {poc_runs}; skipped")
    return out


def score_target(t, dirs, arms, of_data):
    from evaluate import ca_metrics  # same function that produced the recipe's results
    from openfold.data import mmcif_parsing
    from openfold.np import protein, residue_constants

    ca = residue_constants.atom_order["CA"]
    cif = (of_data / "mmcif" / f"{t['pdb']}.cif").read_text()
    mmcif = mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=cif).mmcif_object
    gt_pos, gt_mask = mmcif_parsing.get_atom_coords(mmcif, t["chain"])
    aatype = [residue_constants.restype_order.get(a, 20) for a in mmcif.chain_to_seqres[t["chain"]]]
    rows = []
    for arm, run in dirs.items():
        if arms[arm]["targets"] == "msa109" and t["group"] != "msa109":
            continue
        row = {"arm": arm, "group": t["group"], "tag": t["tag"], "length": int(t["length"])}
        pdb = next(run.glob(f"predictions/{t['tag']}_*_unrelaxed.pdb"), None)
        if pdb is None:
            rows.append(row)
            continue
        text = pdb.read_text()
        pred = protein.from_pdb_string(text)
        if list(pred.aatype) != aatype:
            raise ValueError(f"{pdb}: sequence differs from SEQRES")
        timings_file = run / "timings.json"
        timings = json.loads(timings_file.read_text()) if timings_file.exists() else {}
        rows.append({**row, **ca_metrics(pred.atom_positions, gt_pos, gt_mask),
                     "plddt": float(pred.b_factors[:, ca].mean()),
                     "inference_s": timings.get(t["tag"], {}).get("inference", ""),
                     "pdb_sha256": hashlib.sha256(text.encode()).hexdigest()})
    return rows


def main():
    of_data, of_runs, poc_runs, recipe = (env_path(k) for k in ("OF_DATA", "OF_RUNS", "POC_RUNS", "RECIPE_DIR"))
    sys.path.insert(0, str(recipe / "scripts"))  # evaluate.py of the inference recipe
    results = results_dir()
    arms = load_arms()
    dirs = arm_dirs(arms, of_runs, poc_runs)
    recipe_rows = {r["tag"]: r for r in read_tsv(recipe / "results" / "data_manifest.tsv")}
    targets = [{**recipe_rows[r["tag"]], **r} for r in load_manifest(results)]
    work = partial(score_target, dirs=dirs, arms=arms, of_data=of_data)
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        rows = [r for rs in pool.map(work, targets) for r in rs]
    order = list(dirs)
    rows.sort(key=lambda r: (order.index(r["arm"]), r["tag"]))
    with open(results / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, restval="")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    done = sum("lddt_ca" in r for r in rows)
    print(f"{done} predictions scored, {len(rows) - done} missing, {len(dirs)} arms")
    for arm in dirs:
        missing = [r["tag"] for r in rows if r["arm"] == arm and "lddt_ca" not in r]
        if missing:
            print(f"  {arm}: missing {len(missing)}: {' '.join(missing[:10])}")


if __name__ == "__main__":
    main()
