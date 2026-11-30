#!/usr/bin/env python
"""Score every arm against the experimental structures, with the inference recipe's own metric code.

- lDDT-Ca, GDT-TS, Ca-RMSD: ca_metrics() imported from ../rosette2237-cameo-inference/scripts/evaluate.py
- Reference arms from the recipe's canonical run: msa_full (OpenFold, no templates; same weights as the
  depth series) and msa_full_templates (OpenFold finetuning_ptm_2 with templates)
- Writes results/metrics.csv: one row per arm x target, with pLDDT, GPU seconds and the PDB file's sha256
"""
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RECIPE = Path(os.environ["RECIPE_DIR"])
sys.path.insert(0, str(RECIPE / "scripts"))
from evaluate import ca_metrics  # noqa: E402  (same function that produced the recipe's results)
from openfold.data import mmcif_parsing  # noqa: E402
from openfold.np import protein, residue_constants  # noqa: E402

OF_DATA, OF_RUNS, POC_RUNS = (Path(os.environ[k]) for k in ("OF_DATA", "OF_RUNS", "POC_RUNS"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
CA = residue_constants.atom_order["CA"]
ARMS = {"msa_full": OF_RUNS / "cameo" / "openfold_no_templates",
        "msa_full_templates": OF_RUNS / "cameo" / "openfold_templates",
        **{p.name: p for p in sorted(POC_RUNS.iterdir()) if p.is_dir()}}


def expected_group(arm):
    return "msa109" if arm.startswith("msa") or arm.endswith("templates") else "all181"


def score_target(t):
    cif = (OF_DATA / "mmcif" / f"{t['pdb']}.cif").read_text()
    mmcif = mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=cif).mmcif_object
    gt_pos, gt_mask = mmcif_parsing.get_atom_coords(mmcif, t["chain"])
    aatype = [residue_constants.restype_order.get(a, 20) for a in mmcif.chain_to_seqres[t["chain"]]]
    rows = []
    for arm, run in ARMS.items():
        if expected_group(arm) == "msa109" and t["group"] != "msa109":
            continue
        row = {"arm": arm, "group": t["group"], "tag": t["tag"], "length": int(t["length"])}
        pdb = next(run.glob(f"predictions/{t['tag']}_*_unrelaxed.pdb"), None)
        if pdb is None:
            rows.append(row)
            continue
        text = pdb.read_text()
        pred = protein.from_pdb_string(text)
        assert list(pred.aatype) == aatype, f"{pdb}: sequence differs from SEQRES"
        timings = json.loads((run / "timings.json").read_text())
        rows.append({**row, **ca_metrics(pred.atom_positions, gt_pos, gt_mask),
                     "plddt": float(pred.b_factors[:, CA].mean()),
                     "inference_s": timings[t["tag"]]["inference"],
                     "pdb_sha256": hashlib.sha256(text.encode()).hexdigest()})
    return rows


def main():
    recipe = {r["tag"]: r for r in csv.DictReader(open(RECIPE / "results" / "data_manifest.tsv"), delimiter="\t")}
    targets = [{**recipe[r["tag"]], **r} for r in csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t")]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        rows = [r for rs in pool.map(score_target, targets) for r in rs]
    cols = ["arm", "group", "tag", "length", "lddt_ca", "gdt_ts", "rmsd_ca", "plddt", "inference_s", "pdb_sha256"]
    rows.sort(key=lambda r: (list(ARMS).index(r["arm"]), r["tag"]))
    with open(RESULTS / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, restval="")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    done = sum("lddt_ca" in r for r in rows)
    print(f"{done} predictions scored, {len(rows) - done} missing, {len(ARMS)} arms")
    for arm in ARMS:
        missing = [r["tag"] for r in rows if r["arm"] == arm and "lddt_ca" not in r]
        if missing:
            print(f"  {arm}: missing {len(missing)}: {' '.join(missing[:10])}")


if __name__ == "__main__":
    main()
