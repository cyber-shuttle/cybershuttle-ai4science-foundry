#!/usr/bin/env python
"""MSA depth of the 109 MSA targets (full deduplicated OpenProteinSet MSA, as OpenFold reads it).

- n_seq: number of sequences after OpenFold's deduplication (query included)
- n_eff: sum over sequences of 1 / (number of sequences with >= 80% identity to it, itself included).
  Identity = identical residues / positions where neither sequence has a gap.
- Writes msa_stats.tsv in $POC_RESULTS. Uses the GPU when there is one (the largest MSA has ~19,000 sequences).

Usage (after 'source scripts/config.sh && activate_env'): python scripts/msa_stats.py
"""
import csv

import numpy as np
import torch
from openfold.data import parsers
from openfold.np import residue_constants

from poc_common import env_path, results_dir

GAP = residue_constants.HHBLITS_AA_TO_ID["-"]
LUT = np.full(256, residue_constants.HHBLITS_AA_TO_ID["X"], dtype=np.int64)
for aa, i in residue_constants.HHBLITS_AA_TO_ID.items():
    LUT[ord(aa)] = i


@torch.no_grad()
def n_eff(seqs, threshold=0.8, chunk=4096, device=None):
    """Effective number of sequences of an aligned MSA (all rows the same length, gaps as '-')."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ids = torch.from_numpy(LUT[np.frombuffer("".join(seqs).encode(), np.uint8)].reshape(len(seqs), -1)).to(device)
    present = (ids != GAP).float()
    onehot = torch.nn.functional.one_hot(ids, GAP + 1)[..., :GAP].float().flatten(1)  # gap column dropped
    counts = torch.empty(len(seqs), device=device)
    for i in range(0, len(seqs), chunk):
        same = onehot[i : i + chunk] @ onehot.T
        aligned = present[i : i + chunk] @ present.T
        counts[i : i + chunk] = ((same >= threshold * aligned) & (aligned > 0)).sum(1).float()
    return float((1.0 / counts.clamp(min=1)).sum())


def main():
    torch.backends.cuda.matmul.allow_tf32 = False  # exact integer counts
    full = env_path("POC_DATA") / "msa_depth" / "full"
    if not full.is_dir():
        raise SystemExit(f"{full} not found: run scripts/prepare_inputs.py first")
    rows = []
    for d in sorted(full.iterdir()):
        msa = parsers.parse_a3m((d / "msa.a3m").read_text())
        rows.append({"tag": d.name, "length": len(msa.sequences[0]), "n_seq": len(msa.sequences),
                     "n_eff": round(n_eff(msa.sequences), 2)})
        print(rows[-1], flush=True)
    with open(results_dir() / "msa_stats.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
