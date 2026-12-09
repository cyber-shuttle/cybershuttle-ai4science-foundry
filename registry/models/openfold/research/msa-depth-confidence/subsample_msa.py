#!/usr/bin/env python3
"""Cut each target's ColabFold MSA down to a fixed number of sequences.

For every target with an MSA under inputs/msa/<id>/, this pools the
sequences of all its .a3m.gz files, removes duplicates (same aligned
sequence), keeps the query as the first row, and draws the other rows at
random with a fixed seed. It writes one file per depth:

  <out>/d<N>/<id>/subsampled.a3m     the query plus N-1 sampled sequences

Depth 1 is the query alone, the same input as the single-sequence condition.
If a target has fewer sequences than a depth asks for, all are kept and the
script says so.

OpenFold reads every .a3m file in a target's alignment folder, so each
d<N>/<id>/ folder can be passed straight to --use_precomputed_alignments.
OpenFold samples at most 512 cluster rows by default and passes the rest to
its extra-MSA stack, so above 512 sequences the depth effect only reaches the
model through that stack.

usage: python subsample_msa.py OUT_DIR [--depths 1 16 128 1024] [--seed 0]
"""

import argparse
import gzip
import random
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
MSA_DIR = RESEARCH_DIR / "inputs" / "msa"


def read_a3m(text):
    """Return a list of (header, sequence) from a3m text."""
    records, header, seq = [], None, []
    for line in text.replace("\x00", "\n").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(seq)))
            header, seq = line[1:], []
        else:
            seq.append(line)
    if header is not None:
        records.append((header, "".join(seq)))
    return records


def aligned_key(seq):
    """The sequence as aligned to the query: a3m lowercase letters are insertions."""
    return "".join(c for c in seq if not c.islower())


def pooled_msa(target_dir):
    files = sorted(target_dir.glob("*.a3m.gz"), key=lambda p: (not p.name.startswith("uniref"), p.name))
    query, rows, seen = None, [], set()
    for f in files:
        records = read_a3m(gzip.decompress(f.read_bytes()).decode())
        if not records:
            continue
        if query is None:
            query = records[0]
            seen.add(aligned_key(query[1]))
        for header, seq in records[1:]:
            key = aligned_key(seq)
            if key in seen:
                continue
            seen.add(key)
            rows.append((header, seq))
    if query is None:
        raise ValueError(f"no sequences in {target_dir}")
    return query, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="+", help="target ids to process (default: all)")
    args = parser.parse_args()

    targets = sorted(p for p in MSA_DIR.iterdir() if p.is_dir())
    if args.only:
        targets = [p for p in targets if p.name in args.only]
    if not targets:
        raise SystemExit(f"no MSAs under {MSA_DIR}; run fetch_inputs.py first")

    for target_dir in targets:
        query, rows = pooled_msa(target_dir)
        # One shuffle per target, so a deeper MSA always contains the shallower ones.
        order = list(range(len(rows)))
        random.Random(f"{args.seed}:{target_dir.name}").shuffle(order)
        for depth in args.depths:
            keep = [rows[i] for i in order[: max(depth - 1, 0)]]
            out = args.out_dir / f"d{depth}" / target_dir.name / "subsampled.a3m"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(f">{h}\n{s}\n" for h, s in [query] + keep))
            note = "" if len(keep) == depth - 1 else f" (only {len(keep) + 1} available)"
            print(f"{target_dir.name} d{depth}: {len(keep) + 1} sequences{note}")
        print(f"{target_dir.name}: {len(rows) + 1} unique sequences in the full MSA")


if __name__ == "__main__":
    main()
