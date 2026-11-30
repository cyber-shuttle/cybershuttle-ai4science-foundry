#!/usr/bin/env python
"""Stage PoC inputs under $POC_DATA; write results/poc_manifest.tsv and results/adapter_train_chains.tsv.

- Test set: the inference recipe's 181 CAMEO window chains (<= 700 residues).
  msa109 = chains with OpenProteinSet alignments; post72 = released after its PDB snapshot (no MSA).
- MSA depth series (msa109): query + N-1 sequences from a seeded permutation of the deduplicated
  OpenProteinSet MSA (nested subsets: n4 contains n2, ...), one a3m file per target. "full" keeps every
  sequence in OpenFold's own read order; it is a control that must reproduce the recipe's predictions.
- SoloSeq + templates (msa109): the recipe's pdb70_hits.hhr; embed.py adds the embedding file.
- Adapter training set: 2,000 PDB chains released on or before SOLOSEQ_TRAIN_CUTOFF (before the CAMEO
  window), 50-600 residues, standard amino acids, one chain per entry, none identical to a test chain.
- Reference embeddings: up to 10 of OpenFold's own ESM-1b training embeddings for training chains, so
  embed.py can check that our embeddings match the ones SoloSeq was trained on.
"""
import csv
import hashlib
import json
import os
import shutil
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from openfold.data import mmcif_parsing, parsers

OF_DATA, POC_DATA, RECIPE = (Path(os.environ[k]) for k in ("OF_DATA", "POC_DATA", "RECIPE_DIR"))
CUTOFF = os.environ["SOLOSEQ_TRAIN_CUTOFF"]
RESULTS = Path(__file__).resolve().parents[1] / "results"
DEPTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SEED = 0
N_TRAIN, TRAIN_LEN, N_REFERENCE = 2000, (50, 600), 10
PDB_SEQRES = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt"
S3 = "https://openfold.s3.amazonaws.com"
LOWER = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(part, path)
    return path


def seqres(t):
    cif = (OF_DATA / "mmcif" / f"{t['pdb']}.cif").read_text()
    return mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=cif).mmcif_object.chain_to_seqres[t["chain"]]


def dedup_msa(aln_dir, query):
    """The MSA exactly as OpenFold builds it: a3m files in os.listdir() order (as in
    DataPipeline._parse_msa_data), first occurrence of each aligned sequence (as in make_msa_features)."""
    names = os.listdir(aln_dir)
    assert not [n for n in names if n.endswith(".sto")], f"{aln_dir}: .sto files are not handled"
    entries, seen = [], set()
    for name in names:
        if name.endswith(".a3m"):
            seqs, descs = parsers.parse_fasta((aln_dir / name).read_text())
            for raw, desc in zip(seqs, descs):
                key = raw.translate(LOWER)
                if key not in seen:
                    seen.add(key)
                    entries.append((desc, raw))
    assert entries[0][1].translate(LOWER) == query, f"{aln_dir}: first sequence is not the query"
    return entries


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def stage_msa(t):
    """Depth series + template dir for one msa109 target."""
    tag, aln = t["tag"], OF_DATA / "alignments" / t["tag"]
    entries = dedup_msa(aln, t["seq"])
    a3m = lambda rows: "".join(f">{d}\n{s}\n" for d, s in rows)
    perm = np.random.default_rng(SEED).permutation(np.arange(1, len(entries)))
    for n in DEPTHS:
        keep = [0] + sorted(perm[: n - 1].tolist())
        write(POC_DATA / "msa_depth" / f"n{n}" / tag / "msa.a3m", a3m(entries[i] for i in keep))
    full = POC_DATA / "msa_depth" / "full" / tag / "msa.a3m"
    write(full, a3m(entries))
    hhr = POC_DATA / "emb" / "esm1b_templates" / tag / "pdb70_hits.hhr"
    hhr.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(aln / "pdb70_hits.hhr", hhr)
    return {"n_msa_dedup": len(entries), "msa_full_sha256": sha256(full)}


def adapter_training_set(test_seqs, test_pdbs):
    path = fetch(PDB_SEQRES, POC_DATA / "adapter" / "pdb_seqres.txt")
    cache = json.loads((OF_DATA / "mmcif_cache.json").read_text())
    by_seq, used_pdbs = {}, set()
    header = None
    for line in open(path):
        if line.startswith(">"):
            header = line[1:].split()
            continue
        seq = line.strip()
        chain, mol = header[0], header[1]
        pdb = chain.split("_")[0]
        date = cache.get(pdb, {}).get("release_date")
        if (mol != "mol:protein" or not date or date > CUTOFF or pdb in test_pdbs or pdb in used_pdbs
                or not TRAIN_LEN[0] <= len(seq) <= TRAIN_LEN[1] or set(seq) - STANDARD
                or seq in test_seqs or seq in by_seq):
            continue
        by_seq[seq] = (chain, date)
        used_pdbs.add(pdb)
    pool = sorted((c, s, d) for s, (c, d) in by_seq.items())
    pick = np.random.default_rng(SEED).choice(len(pool), N_TRAIN, replace=False)
    chosen = [pool[i] for i in sorted(pick)]
    write(POC_DATA / "adapter" / "train.fasta", "".join(f">{c}\n{s}\n" for c, s, _ in chosen))
    with open(RESULTS / "adapter_train_chains.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["chain", "release_date", "length"])
        w.writerows((c, d, len(s)) for c, s, d in chosen)
    return chosen, {"pdb_seqres_sha256": sha256(path), "n_candidates": len(pool), "n_train": len(chosen)}


def reference_embeddings(chosen):
    """A few of OpenFold's published ESM-1b SoloSeq training embeddings (named by a duplicate-group member)."""
    groups = {c: g for g in (line.split() for line in open(OF_DATA / "duplicate_pdb_chains.txt")) for c in g}
    out, found = POC_DATA / "adapter" / "reference_esm1b", []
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
    manifest = list(csv.DictReader(open(RECIPE / "results" / "data_manifest.tsv"), delimiter="\t"))
    groups = {"ok": "msa109", "excluded: no OpenProteinSet alignment": "post72"}
    tests = [{**t, "group": groups[t["status"]]} for t in manifest if t["set"] == "cameo" and t["status"] in groups]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with ProcessPoolExecutor(workers) as pool:
        for t, s in zip(tests, pool.map(seqres, tests)):
            t["seq"] = s
    for t in tests:
        assert len(t["seq"]) == int(t["length"]), t["tag"]
        if t["group"] == "msa109":  # identical to the recipe's staged FASTA
            assert (OF_DATA / "fasta" / "cameo" / f"{t['tag']}.fasta").read_text() == f">{t['tag']}\n{t['seq']}\n"
        for d in ("all181", t["group"]):
            write(POC_DATA / "fasta" / d / f"{t['tag']}.fasta", f">{t['tag']}\n{t['seq']}\n")

    msa = [t for t in tests if t["group"] == "msa109"]
    with ProcessPoolExecutor(workers) as pool:
        for t, stats in zip(msa, pool.map(stage_msa, msa)):
            t.update(stats)

    chosen, info = adapter_training_set({t["seq"] for t in tests}, {t["pdb"] for t in tests})
    info["reference_embeddings"] = reference_embeddings(chosen)
    info.update(depths=DEPTHS, seed=SEED, cutoff=CUTOFF, n_msa109=len(msa), n_post72=len(tests) - len(msa))
    (RESULTS / "poc_inputs.json").write_text(json.dumps(info, indent=2) + "\n")

    cols = ["tag", "group", "cameo_date", "length", "seq_sha256", "n_msa_dedup", "msa_full_sha256"]
    with open(RESULTS / "poc_manifest.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows({**t, "seq_sha256": hashlib.sha256(t["seq"].encode()).hexdigest()} for t in tests)
    print(json.dumps({k: v for k, v in info.items() if k != "reference_embeddings"}, indent=2))
    print(len(info["reference_embeddings"]), "reference embeddings:", " ".join(info["reference_embeddings"]))


if __name__ == "__main__":
    main()
