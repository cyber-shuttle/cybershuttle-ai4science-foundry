#!/usr/bin/env python
"""Second half of check_rng_order.sh: compare targets predicted alone with the same targets in the 109-target run.

- Byte identity of the predicted PDB files, and lDDT-Ca of both (the recipe's ca_metrics)
- Writes rng_order_check.json in $POC_RESULTS

Usage: python scripts/compare_rng_order.py <dir with the solo run's predictions/> <tag> [<tag> ...]
"""
import argparse
import sys
from pathlib import Path

from poc_common import env_path, read_tsv, results_dir, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("alone", type=Path, help="output directory of the run with only these targets")
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    of_data, poc_runs, recipe = env_path("OF_DATA"), env_path("POC_RUNS"), env_path("RECIPE_DIR")
    sys.path.insert(0, str(recipe / "scripts"))
    from evaluate import ca_metrics
    from openfold.data import mmcif_parsing
    from openfold.np import protein

    targets = {r["tag"]: r for r in read_tsv(recipe / "results" / "data_manifest.tsv")}
    full, alone = poc_runs / "msa_full_rewrite" / "predictions", args.alone / "predictions"
    out = {}
    for tag in args.tags:
        t = targets[tag]
        mm = mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=(of_data / "mmcif" / f"{t['pdb']}.cif").read_text()).mmcif_object
        gt = mmcif_parsing.get_atom_coords(mm, t["chain"])
        files = [next(d.glob(f"{tag}_*_unrelaxed.pdb"), None) for d in (full, alone)]
        if None in files:
            raise SystemExit(f"{tag}: prediction missing in {full if files[0] is None else alone}")
        a, b = (f.read_text() for f in files)
        la, lb = (ca_metrics(protein.from_pdb_string(x).atom_positions, *gt)["lddt_ca"] for x in (a, b))
        out[tag] = {"byte_identical": a == b, "lddt_ca_in_109_target_run": la, "lddt_ca_alone": lb, "diff": lb - la}
        print(tag, out[tag])
    write_json(results_dir() / "rng_order_check.json", out)


if __name__ == "__main__":
    main()
