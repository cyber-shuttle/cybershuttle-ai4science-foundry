#!/usr/bin/env python
"""Per-residue embeddings from ESM-1b and four ESM-2 sizes (final layer after its LayerNorm, BOS/EOS removed,
as OpenFold SoloSeq expects; same extraction as openfold/scripts/precompute_embeddings.py).

- Test chains (181):        $POC_DATA/emb_raw/<model>/<tag>.pt        float32 [L, d]
- Training chains (2,000):  $POC_DATA/adapter/<model>_train.pt        float16 [sum L, d] + offsets
- Check: our ESM-1b embeddings vs OpenFold's published SoloSeq training embeddings (same chains)
- Writes embedding_check.json and embedding_timings.json in $POC_RESULTS

Usage (GPU; after 'source scripts/config.sh && activate_env'):
    python scripts/embed.py                                  # all five models
    python scripts/embed.py --models esm1b_t33_650M_UR50S    # a subset; other entries of the JSON files are kept
"""
import argparse
import json
import time
from pathlib import Path

import esm
import torch

from poc_adapters import ESM1B_LAYER, load
from poc_common import env_path, read_json, results_dir, write_json

MODELS = {  # checkpoint name: final layer
    "esm1b_t33_650M_UR50S": 33,
    "esm2_t12_35M_UR50D": 12,
    "esm2_t30_150M_UR50D": 30,
    "esm2_t33_650M_UR50D": 33,
    "esm2_t36_3B_UR50D": 36,
}
TOKS_PER_BATCH = 4096  # default of openfold/scripts/precompute_embeddings.py; ESM-2 3B fits a 16 GB GPU
ESM1B_MAX_RESIDUES = 1022  # ESM-1b has learned positions for 1,024 tokens (BOS + 1,022 residues + EOS)


def read_fasta(paths):
    """Two-line FASTA records (as written by prepare_inputs.py) -> [(label, sequence)]."""
    items = []
    for p in paths:
        lines = Path(p).read_text().split("\n")
        items += [(lines[i][1:].split()[0], lines[i + 1]) for i in range(0, len(lines) - 1, 2) if lines[i].startswith(">")]
    return items


def batches(items, toks_per_batch=TOKS_PER_BATCH):
    """Length-sorted batches whose padded size (longest sequence + BOS/EOS, times batch size) fits the budget."""
    items = sorted(items, key=lambda x: len(x[1]))
    batch, longest = [], 0
    for item in items:
        longest = max(longest, len(item[1]) + 2)  # BOS + EOS
        if batch and longest * (len(batch) + 1) > toks_per_batch:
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("embed.py needs a CUDA GPU (submit scripts/embed_and_fit.sh)")
    poc_data, poc_weights, results = env_path("POC_DATA"), env_path("POC_WEIGHTS"), results_dir()
    tests = read_fasta(sorted((poc_data / "fasta" / "all181").glob("*.fasta")))
    train = read_fasta([poc_data / "adapter" / "train.fasta"])
    if len(tests) != 181 or len(train) == 0:
        raise SystemExit(f"expected 181 test chains and the adapter training set, found {len(tests)} and {len(train)}: "
                         "run scripts/prepare_inputs.py first")
    longest = max(len(s) for _, s in tests + train)
    test_len = {tag: len(seq) for tag, seq in tests}
    timings = read_json(results / "embedding_timings.json", default={})
    check = None
    for name in args.models:
        layer = MODELS[name]
        if name.startswith("esm1b") and longest > ESM1B_MAX_RESIDUES:
            raise SystemExit(f"{name} embeds at most {ESM1B_MAX_RESIDUES} residues; the longest input has {longest}")
        t0 = time.time()
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(poc_weights / "esm" / f"{name}.pt")
        model = model.eval().cuda()
        dim = model.embed_dim if hasattr(model, "embed_dim") else model.args.embed_dim  # ESM-2 / ESM-1b
        load_s = time.time() - t0
        torch.cuda.synchronize()
        t0 = time.time()
        emb = embed(model, alphabet, layer, tests)
        torch.cuda.synchronize()
        test_s = time.time() - t0
        out = poc_data / "emb_raw" / name
        out.mkdir(parents=True, exist_ok=True)
        for tag, e in emb.items():
            if e.shape != (test_len[tag], dim) or not torch.isfinite(e).all():
                raise SystemExit(f"{name} {tag}: bad embedding, shape {tuple(e.shape)}")
            torch.save(e.clone(), out / f"{tag}.pt")
        tr = embed(model, alphabet, layer, train)
        labels = [label for label, _ in train]
        offsets = torch.tensor([0] + [len(tr[c]) for c in labels]).cumsum(0)
        torch.save({"labels": labels, "offsets": offsets, "emb": torch.cat([tr[c] for c in labels]).half()},
                   poc_data / "adapter" / f"{name}_train.pt")
        timings[name] = {"layer": layer, "dim": dim, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                         "load_s": load_s, "test_181_chains_s": test_s, "per_chain_ms": 1000 * test_s / len(tests),
                         "gpu": torch.cuda.get_device_name(), "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30}
        print(name, json.dumps(timings[name]), flush=True)

        if name.startswith("esm1b"):  # same embeddings SoloSeq was trained on?
            check = {}
            for ref in sorted((poc_data / "adapter" / "reference_esm1b").glob("*.pt")):
                r = load(ref)["representations"][ESM1B_LAYER].float()
                ours = tr[ref.stem]
                check[ref.stem] = {"length": len(ours), "max_abs_diff": float((ours - r).abs().max()),
                                   "mean_cosine": float(torch.nn.functional.cosine_similarity(ours, r, dim=1).mean())}
            print("reference check", json.dumps(check), flush=True)
            if not check:
                print("warning: no reference embeddings found; embedding_check.json not written", flush=True)
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write_json(results / "embedding_timings.json", {m: timings[m] for m in MODELS if m in timings})
    if check:
        write_json(results / "embedding_check.json", check)


if __name__ == "__main__":
    main()
