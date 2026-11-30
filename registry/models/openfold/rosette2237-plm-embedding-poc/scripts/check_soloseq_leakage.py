#!/usr/bin/env python
"""Are any test chains in SoloSeq's training data? (network only; runs on a login node in ~1 min)

- Lists OpenFold's published SoloSeq PDB training embeddings, s3://openfold/soloseq_embeddings/soloseq_pdb_embeddings/
  (one <chain>.pt per unique sequence), and dates them with the PDB release dates in mmcif_cache.json
- Checks each of the 181 test chains, and every chain with an identical sequence (duplicate_pdb_chains.txt)
- Writes results/soloseq_leakage_check.json
"""
import csv
import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

OF_DATA, RECIPE = Path(os.environ["OF_DATA"]), Path(os.environ["RECIPE_DIR"])
RESULTS = Path(__file__).resolve().parents[1] / "results"
BUCKET = "https://openfold.s3.amazonaws.com"
PREFIX = "soloseq_embeddings/soloseq_pdb_embeddings/"


def list_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = urllib.request.urlopen(url, timeout=120).read().decode()
        keys += re.findall(r"<Key>(.*?)</Key>", xml)
        token = (re.findall(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml) or [None])[0]
        if token is None:
            return keys


def main():
    names = {k[len(PREFIX):-3] for k in list_keys(PREFIX) if k.endswith(".pt")}
    cache = json.loads((OF_DATA / "mmcif_cache.json").read_text())
    dates = sorted(d for d in (cache.get(n.split("_")[0], {}).get("release_date") for n in names) if d)
    groups = {c: g for g in (line.split() for line in open(OF_DATA / "duplicate_pdb_chains.txt")) for c in g}
    tests = [r for r in csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t")]
    hits = [t["tag"] for t in tests if names & set([t["tag"]] + groups.get(t["tag"], []))]
    out = {"n_training_pdb_embeddings": len(names), "n_dated": len(dates),
           "latest_release_date": dates[-1], "earliest_release_date": dates[0],
           "per_month_2021": {m: c for m, c in sorted(Counter(d[:7] for d in dates if d >= "2021").items())},
           "n_test_chains": len(tests), "test_chains_in_training_embeddings": hits,
           "earliest_test_cameo_date": min(t["cameo_date"] for t in tests)}
    (RESULTS / "soloseq_leakage_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
