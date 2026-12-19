#!/usr/bin/env python3
"""Fetch COI sequences for 3 closely-related Drosophila sibling species
(the 'melanogaster subgroup'), as a harder species-discrimination tier than
the first (distantly related) set."""
import time
import requests

SPECIES = ["Drosophila melanogaster", "Drosophila simulans", "Drosophila sechellia"]
N_PER_SPECIES = 10
MIN_LEN, MAX_LEN = 500, 750
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def esearch(species):
    term = f'{species}[Organism] AND COI[Gene] AND {MIN_LEN}:{MAX_LEN}[SLEN]'
    r = requests.get(f"{EUTILS}/esearch.fcgi", params={
        "db": "nuccore", "term": term, "retmax": N_PER_SPECIES * 3, "retmode": "json",
    }, timeout=30)
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]


def efetch_fasta(ids):
    if not ids:
        return ""
    r = requests.get(f"{EUTILS}/efetch.fcgi", params={
        "db": "nuccore", "id": ",".join(ids), "rettype": "fasta", "retmode": "text",
    }, timeout=60)
    r.raise_for_status()
    return r.text


def parse_fasta(text):
    records = []
    header, seq = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(seq)))
            header, seq = line[1:], []
        elif line.strip():
            seq.append(line.strip())
    if header is not None:
        records.append((header, "".join(seq)))
    return records


def main():
    all_records = {}
    for sp in SPECIES:
        ids = esearch(sp)
        print(f"{sp}: {len(ids)} candidate IDs")
        time.sleep(0.4)
        fasta = efetch_fasta(ids[: N_PER_SPECIES * 2])
        records = parse_fasta(fasta)
        kept = []
        for header, seq in records:
            seq = seq.upper()
            if MIN_LEN <= len(seq) <= MAX_LEN and seq.count("N") < 5:
                # exclude obvious cross-contamination / misID flags in header
                if "misidentif" in header.lower() or "unverified" in header.lower():
                    continue
                kept.append((header, seq))
            if len(kept) >= N_PER_SPECIES:
                break
        print(f"  kept {len(kept)} sequences")
        all_records[sp] = kept
        time.sleep(0.4)

    out_path = "/tmp/claude-1000/-home-elliptic/a5d7d5cd-6e5b-46ed-82ff-8e5342c6110d/scratchpad/species-poc/data/coi_sequences_hard.fasta"
    with open(out_path, "w") as f:
        for sp, records in all_records.items():
            slug = sp.replace(" ", "_")
            for i, (header, seq) in enumerate(records):
                f.write(f">{slug}|{i}|{header}\n{seq}\n")
    total = sum(len(v) for v in all_records.values())
    print(f"\nWrote {total} sequences to {out_path}")
    for sp, records in all_records.items():
        print(f"  {sp}: {len(records)}")


if __name__ == "__main__":
    main()
