#!/usr/bin/env python
"""Are any test chains in SoloSeq's training data? (network only; runs on a login node in ~1 min)

- Lists OpenFold's published SoloSeq PDB training embeddings, s3://openfold/soloseq_embeddings/soloseq_pdb_embeddings/
  (one <chain>.pt per unique sequence), and dates them with the PDB release dates in mmcif_cache.json
- Checks each of the 181 test chains, and every chain with an identical sequence (duplicate_pdb_chains.txt)
- Writes soloseq_leakage_check.json in $POC_RESULTS; exits with status 1 if a test chain is found

Usage (after 'source scripts/config.sh && activate_env'): python scripts/check_soloseq_leakage.py
"""
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

from poc_common import env_path, load_manifest, read_json, results_dir, write_json

BUCKET = "https://openfold.s3.amazonaws.com"
PREFIX = "soloseq_embeddings/soloseq_pdb_embeddings/"


def get(url, tries=3):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read().decode()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise SystemExit(f"cannot list {BUCKET} ({e}); the check needs outbound HTTPS")
            time.sleep(5 * (attempt + 1))


def list_keys(prefix):
    """All object keys under prefix (S3 ListObjectsV2, 1,000 per page)."""
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = get(url)
        keys += re.findall(r"<Key>(.*?)</Key>", xml)
        token = (re.findall(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml) or [None])[0]
        if token is None:
            return keys


def main():
    of_data, results = env_path("OF_DATA"), results_dir()
    names = {k[len(PREFIX):-3] for k in list_keys(PREFIX) if k.endswith(".pt")}
    if not names:
        raise SystemExit(f"no training embeddings listed under s3://openfold/{PREFIX}")
    cache = read_json(of_data / "mmcif_cache.json")
    dates = sorted(d for d in (cache.get(n.split("_")[0], {}).get("release_date") for n in names) if d)
    with open(of_data / "duplicate_pdb_chains.txt") as f:
        groups = {c: g for g in (line.split() for line in f) for c in g}
    tests = load_manifest(results)
    hits = [t["tag"] for t in tests if names & set([t["tag"]] + groups.get(t["tag"], []))]
    out = {"n_training_pdb_embeddings": len(names), "n_dated": len(dates),
           "latest_release_date": dates[-1], "earliest_release_date": dates[0],
           "per_month_2021": {m: c for m, c in sorted(Counter(d[:7] for d in dates if d >= "2021").items())},
           "n_test_chains": len(tests), "test_chains_in_training_embeddings": hits,
           "earliest_test_cameo_date": min(t["cameo_date"] for t in tests)}
    write_json(results / "soloseq_leakage_check.json", out)
    print(json.dumps(out, indent=2))
    if hits:
        sys.exit(f"{len(hits)} test chains are in SoloSeq's training embeddings")


if __name__ == "__main__":
    main()
