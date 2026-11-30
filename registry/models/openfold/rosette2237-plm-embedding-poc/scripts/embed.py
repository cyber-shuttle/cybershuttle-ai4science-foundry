#!/usr/bin/env python
"""Per-residue embeddings from ESM-1b and four ESM-2 sizes (final layer after its LayerNorm, as
OpenFold SoloSeq expects; same extraction as openfold/scripts/precompute_embeddings.py).

- Test chains (181):        $POC_DATA/emb_raw/<model>/<tag>.pt        float32 [L, d]
- Training chains (2,000):  $POC_DATA/adapter/<model>_train.pt        float16 [sum L, d] + offsets
- Check: our ESM-1b embeddings vs OpenFold's published SoloSeq training embeddings (same chains)
- Writes results/embedding_check.json and results/embedding_timings.json
"""
import json
import os
import time
from pathlib import Path

import esm
import torch

POC_DATA, POC_WEIGHTS = Path(os.environ["POC_DATA"]), Path(os.environ["POC_WEIGHTS"])
RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {  # checkpoint name: final layer
    "esm1b_t33_650M_UR50S": 33,
    "esm2_t12_35M_UR50D": 12,
    "esm2_t30_150M_UR50D": 30,
    "esm2_t33_650M_UR50D": 33,
    "esm2_t36_3B_UR50D": 36,
}
TOKS_PER_BATCH = 4096  # default of openfold/scripts/precompute_embeddings.py; ESM-2 3B fits a 16 GB GPU


def read_fasta(paths):
    items = []
    for p in paths:
        lines = Path(p).read_text().split("\n")
        items += [(lines[i][1:].split()[0], lines[i + 1]) for i in range(0, len(lines) - 1, 2) if lines[i].startswith(">")]
    return items


def batches(items):
    items = sorted(items, key=lambda x: len(x[1]))
    batch, longest = [], 0
    for item in items:
        longest = max(longest, len(item[1]) + 2)  # BOS + EOS
        if batch and longest * (len(batch) + 1) > TOKS_PER_BATCH:
            yield batch
            batch, longest = [], len(item[1]) + 2
        batch.append(item)
    if batch:
        yield batch


@torch.no_grad()
def embed(model, alphabet, layer, items):
    convert, out = alphabet.get_batch_converter(), {}
    for batch in batches(items):
        labels, strs, toks = convert(batch)
        rep = model(toks.cuda(non_blocking=True), repr_layers=[layer])["representations"][layer]
        for i, (label, s) in enumerate(zip(labels, strs)):
            out[label] = rep[i, 1 : len(s) + 1].float().cpu()
    return out


def main():
    tests = read_fasta(sorted((POC_DATA / "fasta" / "all181").glob("*.fasta")))
    train = read_fasta([POC_DATA / "adapter" / "train.fasta"])
    test_len = {tag: len(seq) for tag, seq in tests}
    timings, check = {}, {}
    for name, layer in MODELS.items():
        t0 = time.time()
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(POC_WEIGHTS / "esm" / f"{name}.pt")
        model = model.eval().cuda()
        dim = model.embed_dim if hasattr(model, "embed_dim") else model.args.embed_dim  # ESM-2 / ESM-1b
        load_s = time.time() - t0
        torch.cuda.synchronize()
        t0 = time.time()
        emb = embed(model, alphabet, layer, tests)
        torch.cuda.synchronize()
        test_s = time.time() - t0
        out = POC_DATA / "emb_raw" / name
        out.mkdir(parents=True, exist_ok=True)
        for tag, e in emb.items():
            assert e.shape == (test_len[tag], dim) and torch.isfinite(e).all(), tag
            torch.save(e.clone(), out / f"{tag}.pt")
        tr = embed(model, alphabet, layer, train)
        labels = [label for label, _ in train]
        offsets = torch.tensor([0] + [len(tr[c]) for c in labels]).cumsum(0)
        torch.save({"labels": labels, "offsets": offsets, "emb": torch.cat([tr[c] for c in labels]).half()},
                   POC_DATA / "adapter" / f"{name}_train.pt")
        timings[name] = {"layer": layer, "dim": dim, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                         "load_s": load_s, "test_181_chains_s": test_s, "per_chain_ms": 1000 * test_s / len(tests),
                         "gpu": torch.cuda.get_device_name(), "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30}
        print(name, json.dumps(timings[name]), flush=True)

        if name.startswith("esm1b"):  # same embeddings SoloSeq was trained on?
            for ref in sorted((POC_DATA / "adapter" / "reference_esm1b").glob("*.pt")):
                r = torch.load(ref, map_location="cpu")["representations"][33].float()
                ours = tr[ref.stem]
                check[ref.stem] = {"length": len(ours), "max_abs_diff": float((ours - r).abs().max()),
                                   "mean_cosine": float(torch.nn.functional.cosine_similarity(ours, r, dim=1).mean())}
            print("reference check", json.dumps(check), flush=True)
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    (RESULTS / "embedding_timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    (RESULTS / "embedding_check.json").write_text(json.dumps(check, indent=2) + "\n")


if __name__ == "__main__":
    main()
