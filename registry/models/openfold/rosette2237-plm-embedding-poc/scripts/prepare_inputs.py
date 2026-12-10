#!/usr/bin/env python
"""Stage PoC inputs under $POC_DATA; write poc_manifest.tsv, adapter_train_chains.tsv and poc_inputs.json.

- Test set: the inference recipe's 181 CAMEO window chains (<= 700 residues).
  msa109 = chains with OpenProteinSet alignments; post72 = released after its PDB snapshot (no MSA).
- MSA depth series (msa109): query + N-1 sequences from a seeded permutation of the deduplicated
  OpenProteinSet MSA (nested subsets: n4 contains n2, ...), one a3m file per target. "full" keeps every
  sequence in OpenFold's own read order; it is a control that must reproduce the recipe's predictions.
- SoloSeq + templates (msa109): the recipe's pdb70_hits.hhr; fit_adapter.py adds the embedding file.
- Adapter training set: 2,000 PDB chains released on or before SOLOSEQ_TRAIN_CUTOFF (before the CAMEO
  window), 50-600 residues, standard amino acids, one chain per entry, none identical to a test chain.
  wwPDB's pdb_seqres.txt changes every week, so by default the chain list committed in
  results/adapter_train_chains.tsv is reused (pinned); --reselect draws a new sample from the current file.
- Reference embeddings: up to 10 of OpenFold's own ESM-1b training embeddings for training chains, so
  embed.py can check that our embeddings match the ones SoloSeq was trained on.

Usage (after 'source scripts/config.sh && activate_env'): python scripts/prepare_inputs.py [--reselect]
"""
import argparse
import csv
import json
import os
import shutil
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from poc_common import COMMITTED_RESULTS, env_path, read_json, read_tsv, results_dir, sha256_file, sha256_text, write_json

DEPTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SEED = 0
N_TRAIN, TRAIN_LEN, N_REFERENCE = 2000, (50, 600), 10
PDB_SEQRES = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt"
S3 = "https://openfold.s3.amazonaws.com"
LOWER = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
TEST_GROUPS = {"ok": "msa109", "excluded: no OpenProteinSet alignment": "post72"}


# ---------------------------------------------------------------- pure functions (unit-tested)

def dedup_msa(aln_dir, query):
    """The MSA exactly as OpenFold builds it: a3m files in os.listdir() order (as in
    DataPipeline._parse_msa_data), first occurrence of each aligned sequence (as in make_msa_features).

    Returns [(description, raw a3m line)]; raw lines keep lowercase insertions (OpenFold's deletion matrix)."""
    from openfold.data import parsers

    aln_dir = Path(aln_dir)
    names = os.listdir(aln_dir)
    if any(n.endswith(".sto") for n in names):
        raise ValueError(f"{aln_dir}: .sto files are not handled")
    entries, seen = [], set()
    for name in names:
        if name.endswith(".a3m"):
            seqs, descs = parsers.parse_fasta((aln_dir / name).read_text())
            for raw, desc in zip(seqs, descs):
                key = raw.translate(LOWER)
                if key not in seen:
                    seen.add(key)
                    entries.append((desc, raw))
    if not entries or entries[0][1].translate(LOWER) != query:
        raise ValueError(f"{aln_dir}: first sequence is not the query")
    return entries


def depth_subsets(n_entries, depths=DEPTHS, seed=SEED):
    """Row indices kept at each depth: the query (row 0) plus the first N-1 rows of one seeded permutation,
    so the subsets are nested. Depths above the MSA size keep every row."""
    perm = np.random.default_rng(seed).permutation(np.arange(1, n_entries))
    return {n: [0] + sorted(perm[: n - 1].tolist()) for n in depths}


def to_a3m(rows):
    return "".join(f">{d}\n{s}\n" for d, s in rows)


def parse_pdb_seqres(path):
    """Yield (chain id, molecule type, sequence) from wwPDB's pdb_seqres.txt."""
    header = None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                header = line[1:].split()
            elif header is not None:
                yield header[0], header[1], line.strip()


def eligible_training_pool(records, dates, cutoff, test_seqs, test_pdbs):
    """Unique-sequence PDB protein chains usable for the adapter (the selection rules in the module docstring).

    records: iterable of (chain, mol, seq); dates: {pdb id: release date}. Returns sorted [(chain, seq, date)]."""
    by_seq, used_pdbs = {}, set()
    for chain, mol, seq in records:
        pdb = chain.split("_")[0]
        date = dates.get(pdb)
        if (mol != "mol:protein" or not date or date > cutoff or pdb in test_pdbs or pdb in used_pdbs
                or not TRAIN_LEN[0] <= len(seq) <= TRAIN_LEN[1] or set(seq) - STANDARD
                or seq in test_seqs or seq in by_seq):
            continue
        by_seq[seq] = (chain, date)
        used_pdbs.add(pdb)
    return sorted((c, s, d) for s, (c, d) in by_seq.items())


def sample_training_chains(pool, n=N_TRAIN, seed=SEED):
    pick = np.random.default_rng(seed).choice(len(pool), n, replace=False)
    return [pool[i] for i in sorted(pick)]


# ---------------------------------------------------------------- staging

def fetch(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(part, path)
    return path


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def seqres(job):
    of_data, t = job
    from openfold.data import mmcif_parsing

    cif = (of_data / "mmcif" / f"{t['pdb']}.cif").read_text()
    return mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=cif).mmcif_object.chain_to_seqres[t["chain"]]


def stage_msa(job):
    """Depth series + template dir for one msa109 target."""
    of_data, poc_data, t = job
    tag, aln = t["tag"], of_data / "alignments" / t["tag"]
    entries = dedup_msa(aln, t["seq"])
    for n, keep in depth_subsets(len(entries)).items():
        write(poc_data / "msa_depth" / f"n{n}" / tag / "msa.a3m", to_a3m(entries[i] for i in keep))
    full = poc_data / "msa_depth" / "full" / tag / "msa.a3m"
    write(full, to_a3m(entries))
    hhr = poc_data / "emb" / "esm1b_templates" / tag / "pdb70_hits.hhr"
    hhr.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(aln / "pdb70_hits.hhr", hhr)
    return {"n_msa_dedup": len(entries), "msa_full_sha256": sha256_file(full)}


def adapter_training_set(poc_data, of_data, cutoff, tests, reselect, results):
    """Select (or reuse the pinned list of) adapter training chains; write train.fasta and the chain list."""
    path = fetch(PDB_SEQRES, poc_data / "adapter" / "pdb_seqres.txt")
    seqres_sha = sha256_file(path)
    dates = {k: v.get("release_date") for k, v in read_json(of_data / "mmcif_cache.json").items()}
    pool = eligible_training_pool(parse_pdb_seqres(path), dates, cutoff,
                                  {t["seq"] for t in tests}, {t["pdb"] for t in tests})
    pinned_tsv = COMMITTED_RESULTS / "adapter_train_chains.tsv"
    pinned_sha = read_json(COMMITTED_RESULTS / "poc_inputs.json", default={}).get("pdb_seqres_sha256")
    if reselect or not pinned_tsv.exists():
        mode, chosen = "selected", sample_training_chains(pool)
    else:
        mode, pinned = "pinned", read_tsv(pinned_tsv)
        seqs = {}
        for chain, mol, seq in parse_pdb_seqres(path):
            if mol == "mol:protein":
                seqs.setdefault(chain, seq)
        missing = [r["chain"] for r in pinned if r["chain"] not in seqs]
        if missing:
            raise SystemExit(f"{len(missing)} pinned training chains are not in {path} (obsoleted?): "
                             f"{' '.join(missing[:10])}; rerun with --reselect to draw a new training set")
        chosen = [(r["chain"], seqs[r["chain"]], r["release_date"]) for r in pinned]
        bad = [c for r, (c, s, d) in zip(pinned, chosen)
               if len(s) != int(r["length"]) or dates.get(c.split("_")[0]) != d]
        if bad:
            raise SystemExit(f"pinned training chains changed length or release date: {' '.join(bad[:10])}")
        if seqres_sha == pinned_sha:  # same wwPDB snapshot: the sampling rule must reproduce the pinned list
            if sample_training_chains(pool) != chosen:
                raise SystemExit("the sampling rule no longer reproduces results/adapter_train_chains.tsv")
        else:
            print(f"note: {path.name} differs from the snapshot behind the pinned list "
                  f"({seqres_sha[:12]} vs {str(pinned_sha)[:12]}); the pinned chains are reused", flush=True)
    fasta = to_a3m((c, s) for c, s, _ in chosen)
    write(poc_data / "adapter" / "train.fasta", fasta)
    with open(results / "adapter_train_chains.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["chain", "release_date", "length"])
        w.writerows((c, d, len(s)) for c, s, d in chosen)
    return chosen, {"pdb_seqres_sha256": seqres_sha, "n_candidates": len(pool), "n_train": len(chosen),
                    "training_set": mode, "train_fasta_sha256": sha256_text(fasta)}


def reference_embeddings(poc_data, of_data, chosen):
    """A few of OpenFold's published ESM-1b SoloSeq training embeddings (named by a duplicate-group member)."""
    with open(of_data / "duplicate_pdb_chains.txt") as f:
        groups = {c: g for g in (line.split() for line in f) for c in g}
    out, found = poc_data / "adapter" / "reference_esm1b", []
    for chain, _, _ in chosen:
        for name in [chain] + [c for c in groups.get(chain, []) if c != chain]:
            try:
                fetch(f"{S3}/soloseq_embeddings/soloseq_pdb_embeddings/{name}.pt", out / f"{chain}.pt")
                found.append(f"{chain}={name}")
                break
            except OSError:
                continue
        if len(found) == N_REFERENCE:
            break
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reselect", action="store_true",
                    help="draw a new adapter training set from the current pdb_seqres.txt instead of the pinned list")
    args = ap.parse_args()
    of_data, poc_data, recipe = env_path("OF_DATA"), env_path("POC_DATA"), env_path("RECIPE_DIR")
    cutoff = os.environ.get("SOLOSEQ_TRAIN_CUTOFF") or sys.exit("SOLOSEQ_TRAIN_CUTOFF is not set (source scripts/config.sh)")
    results = results_dir()
    results.mkdir(parents=True, exist_ok=True)

    manifest = read_tsv(recipe / "results" / "data_manifest.tsv")
    tests = [{**t, "group": TEST_GROUPS[t["status"]]} for t in manifest
             if t["set"] == "cameo" and t["status"] in TEST_GROUPS]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with ProcessPoolExecutor(workers) as pool:
        for t, s in zip(tests, pool.map(seqres, [(of_data, t) for t in tests])):
            t["seq"] = s
    for t in tests:
        if len(t["seq"]) != int(t["length"]):
            raise SystemExit(f"{t['tag']}: SEQRES length {len(t['seq'])} != manifest length {t['length']}")
        if t["group"] == "msa109":  # identical to the recipe's staged FASTA
            staged = (of_data / "fasta" / "cameo" / f"{t['tag']}.fasta").read_text()
            if staged != f">{t['tag']}\n{t['seq']}\n":
                raise SystemExit(f"{t['tag']}: sequence differs from the recipe's staged FASTA")
        for d in ("all181", t["group"]):
            write(poc_data / "fasta" / d / f"{t['tag']}.fasta", f">{t['tag']}\n{t['seq']}\n")

    msa = [t for t in tests if t["group"] == "msa109"]
    with ProcessPoolExecutor(workers) as pool:
        for t, stats in zip(msa, pool.map(stage_msa, [(of_data, poc_data, t) for t in msa])):
            t.update(stats)

    chosen, info = adapter_training_set(poc_data, of_data, cutoff, tests, args.reselect, results)
    info["reference_embeddings"] = reference_embeddings(poc_data, of_data, chosen)
    info.update(depths=DEPTHS, seed=SEED, cutoff=cutoff, n_msa109=len(msa), n_post72=len(tests) - len(msa))
    write_json(results / "poc_inputs.json", info)

    cols = ["tag", "group", "cameo_date", "length", "seq_sha256", "n_msa_dedup", "msa_full_sha256"]
    with open(results / "poc_manifest.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows({**t, "seq_sha256": sha256_text(t["seq"])} for t in tests)
    print(json.dumps({k: v for k, v in info.items() if k != "reference_embeddings"}, indent=2))
    print(len(info["reference_embeddings"]), "reference embeddings:", " ".join(info["reference_embeddings"]))


if __name__ == "__main__":
    main()
