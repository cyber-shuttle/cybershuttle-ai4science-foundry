# Research: HyenaDNA consuming DNABERT-2 embeddings

Research contribution for Assignments 5-6 (Vishal Subramanian Ramasubramanian,
`@vishram1123`). This is a **separate pull request from the original
inference pull request** ([#27](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/27),
`registry/models/hyenadna/vishram1123-genomics/`) per the Assignment 6
requirement, and this directory has no dependency on #27 being merged —
it was branched directly from `upstream/main`.

## Research description

The pattern asked for is the one described in lecture: one model trained or
run on a *different* model's output representations (e.g. BENDR trained on
CEBRA's latents), rather than on its own native input encoding. This is
applied here to two DNA foundation models already present in this Foundry:
[DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M) (117M params,
BPE tokenization + ALiBi, verified reproducible on PACE-ICE in PR #43 of
this course's Foundry) and HyenaDNA.

**Why DNABERT-2 and not Evo 2** (the model originally planned): Evo 2's
smallest released checkpoint (1B params, StripedHyena2) needs
`transformer-engine` and GPU/kernel support that could not be reliably
stood up in the time this project allows. DNABERT-2 is a verified,
already-reproducible Foundry recipe that runs on a single GPU in under a
minute, which made it possible to actually execute this live end to end
instead of only describing it on paper. The extraction → resample →
project → feed-through pattern implemented here is the same pattern an
Evo 2 version would need — only the source checkpoint id and hidden size
would change (see Future Work).

## Implementation

`scripts/dnabert2_hyenadna_bridge.py` (the bridge + forward-pass validation):

1. Runs DNABERT-2 on the input sequence and keeps its **per-token hidden
   states** (`[1, L_bpe, 768]`).
2. **Resamples** that token sequence to HyenaDNA's per-nucleotide sequence
   length via linear interpolation (`resample_to_length`). This is the core
   technical mismatch between the two models: HyenaDNA operates at
   single-nucleotide resolution (one embedding per A/C/G/T/N), while
   DNABERT-2's byte-pair tokenizer produces a *variable* number of
   nucleotides per token. Resampling treats the token embedding sequence as
   a continuous signal — a coarse approximation that assumes tokens are
   evenly spaced, which they are not. Exact alignment would need the
   tokenizer's character-to-token offsets, which this tokenizer (loaded via
   `trust_remote_code=True`) does not expose.
3. **Projects** the resampled 768-dim DNABERT-2 features down to HyenaDNA's
   128-dim embedding space with a trainable `nn.Linear`.
4. Feeds the result through HyenaDNA's own Hyena-operator layers
   (`backbone.layers`, `drop_f`, `ln_f`), **bypassing HyenaDNA's native
   `nn.Embedding(vocab_size=12, ...)` lookup entirely.** No position
   embedding needs adding back: HyenaDNA is built with
   `max_position_embeddings=0` — it gets positional information implicitly
   from the Hyena convolution filters, not a learned position table, so
   `standalone_hyenadna.py`'s `GPT2Embeddings` never instantiates a
   `position_embeddings` submodule for this model (see Troubleshooting).

`scripts/probe_genomic_benchmark.py` (the labeled-task experiment, Assignment
6 addition): reuses the loading/bridging code above unchanged. For a sample
of the cached `dummy_mouse_enhancers_ensembl` GenomicBenchmarks
enhancer-classification task (the same dataset used for the Assignment 2
from-scratch training baseline, val/accuracy 0.711), it computes two
mean-pooled sequence embeddings per example — HyenaDNA's native embedding
and the DNABERT-2-bridged embedding — and fits a logistic-regression probe
on each, reporting test accuracy. Neither pretrained model's own weights
are trained; only the probe's linear head is. This isolates the question
this research is actually about — does the bridged representation preserve
task-relevant structure — more cheaply than full fine-tuning would.

## Current status

- Forward-pass bridge validated live on PACE-ICE (job 7248423): shape/NaN
  check, determinism across repeated runs, sensitivity to a shuffled
  sequence, and an L2-distance comparison against HyenaDNA's own native
  embedding all passed. See "Execution evidence" below.
- Labeled-task linear-probe comparison run live on PACE-ICE (job 7645118)
  against the `dummy_mouse_enhancers_ensembl` task: a probe on HyenaDNA's
  native embedding reaches 0.780 test accuracy; the DNABERT-2-bridged
  embedding reaches 0.713, essentially tied with the 0.711 from-scratch
  Assignment 2 baseline. See "Execution evidence" below.

## Known limitations

- **The resampling step is a real approximation, not a detail.** Treating
  BPE tokens as evenly spaced across a sequence is almost certainly wrong
  at the level of individual tokens (DNABERT-2's BPE vocabulary has
  variable-length tokens), so any signal this pathway carries is at the
  resolution of "roughly this region of the sequence," not
  single-nucleotide precision — which is arguably HyenaDNA's main selling
  point relative to other genomic models, so this bridge sacrifices some of
  exactly what makes HyenaDNA useful as the receiving model.
- **Only the probe's linear head is trained; the bridge projection and both
  pretrained backbones are frozen.** A stronger experiment would jointly
  fine-tune the projection (and optionally HyenaDNA's own layers) against
  the labeled task, rather than using frozen bridged features.
- **Mean pooling discards position information** when forming the
  sequence-level embedding used by the probe; a task head that attends over
  the full per-position output (as a real downstream task would) could
  behave differently.

## Dependencies

- Python 3.10, in a dedicated conda env separate from `hyena-dna`'s own
  (`dna-bridge`) — DNABERT-2's `trust_remote_code` model class and
  HyenaDNA's standalone code only need `torch` + `transformers` + `einops`
  between them, so combining them in one env avoids two separate jobs with
  an intermediate file.
- `torch==1.13.1+cu117`, `torchvision==0.14.1+cu117` (Ampere-or-older GPU;
  `--constraint=nvidia-gpu` on PACE-ICE's heterogeneous `ice-gpu` partition
  to avoid AMD nodes).
- `transformers==4.29.2`, `tokenizers==0.13.3`, `huggingface_hub==0.16.4`,
  `einops==0.6.1`, `numpy==1.24.4`, `omegaconf`, `scikit-learn`, `scipy`,
  `regex`.

## Dataset / model acquisition

- HyenaDNA checkpoint (`hyenadna-tiny-1k-seqlen`): auto-cloned from
  `https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen` via `git lfs`
  the first time `load_hyenadna()` runs (see
  `scripts/dnabert2_hyenadna_bridge.py`).
- DNABERT-2 (`zhihan1996/DNABERT-2-117M`, pinned revision
  `7bce263b15377fc15361f52cfab88f8b586abda0`): auto-downloaded via
  `transformers.AutoModel`/`AutoTokenizer` the first time `load_dnabert2()`
  runs.
- GenomicBenchmarks `dummy_mouse_enhancers_ensembl`: same dataset and cache
  location used by the original Assignment 2 training recipe
  (`registry/models/hyenadna/vishram1123-genomics/`); one sequence per
  `.txt` file under `<data-dir>/{train,test}/{positive,negative}/`.

## Execution instructions

```bash
# one-time env setup
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -p ~/scratch/.conda/envs/dna-bridge python=3.10
conda activate ~/scratch/.conda/envs/dna-bridge
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
pip install transformers==4.29.2 tokenizers==0.13.3 huggingface_hub==0.16.4 \
    einops==0.6.1 numpy==1.24.4 omegaconf scikit-learn scipy regex

export PYTHONNOUSERSITE=1   # see Troubleshooting -- do not skip this
export HYENADNA_REPO=~/scratch/hyena-dna
export HF_HOME=~/scratch/.cache/huggingface

# forward-pass bridge validation
python scripts/dnabert2_hyenadna_bridge.py --fasta data/example.fasta \
    --output results/bridge-embedding.pt

# labeled-task probe comparison
python scripts/probe_genomic_benchmark.py \
    --data-dir ~/scratch/hyena-dna/data/genomic_benchmark/dummy_mouse_enhancers_ensembl \
    --train-per-class 150 --test-per-class 75
```

Both scripts were run via `sbatch` on PACE-ICE in practice (`--gres=gpu:1
--constraint=nvidia-gpu`), not directly on the login node — see
`logs/` for the submitted job scripts' output.

## Execution evidence

### Forward-pass bridge validation (job 7248423)

Full output: [`logs/dnabert2-hyenadna-bridge-7248423.out`](logs/dnabert2-hyenadna-bridge-7248423.out).
Saved tensors: [`results/bridge-embedding.pt`](results/bridge-embedding.pt).

```
input length: 628 nt
[bridge] DNABERT-2 tokens: 127  ->  resampled to HyenaDNA length: 630
[bridge] output shape: (1, 630, 128)  nan=False  inf=False
[determinism] L2 distance across repeated runs: 0.00e+00
[sensitivity] L2 distance, real vs shuffled sequence: 152.23
[comparison] L2 distance, DNABERT-2-bridged vs HyenaDNA-native embedding
  (same sequence): 163.57  (native norm scale: 243.00, bridged norm scale: 247.68)
BRIDGE VALIDATION PASSED
```

Reading this: the bridged pathway is deterministic, responds to the actual
sequence content (shuffled sequence L2 152.23 vs. 0 for determinism), and
produces finite, correctly-shaped output. The bridged and native embeddings
of the same sequence are at a comparable norm scale (247.68 vs. 243.00) but
represent genuinely different points in embedding space (L2 163.57) — i.e.
HyenaDNA's layers do something non-degenerate with a foreign model's
representations rather than just passing them through.

### Labeled-task linear-probe comparison (job 7645118)

Full output: [`logs/genomic-benchmark-probe-7645118.out`](logs/genomic-benchmark-probe-7645118.out).
300 train / 150 test examples, balanced across the two classes.

```
[probe:hyenadna-native] test accuracy: 0.780
[probe:dnabert2-bridged] test accuracy: 0.713

=== SUMMARY ===
HyenaDNA-native embedding + linear probe:  0.780
DNABERT-2-bridged embedding + linear probe: 0.713
Assignment 2 from-scratch trained baseline: 0.711
PROBE RUN COMPLETE
```

Reading this: a linear probe on HyenaDNA's own frozen native embedding
(0.780) outperforms both the DNABERT-2-bridged embedding (0.713) and the
from-scratch Assignment 2 baseline (0.711) on this task. The bridged
embedding is essentially tied with the from-scratch baseline, despite
using a *frozen*, randomly-initialized projection (only the probe's linear
head was fit) — it carries real task-relevant signal, just not as much as
HyenaDNA's own representation of the same sequence. This is consistent
with the Known limitations above: mean-pooling and the resampling
approximation both discard information that HyenaDNA's native,
single-nucleotide-resolution embedding retains. It does not show the
bridged pathway is a better encoder than HyenaDNA's own — only that a
foreign model's representations, routed through this projection, are not
degenerate for this task either.

## Observations

- **Getting the environment right took far more iteration than the model
  code itself.** Six consecutive job failures before the first clean
  forward-pass run, none of them in the bridging logic itself — see
  Troubleshooting. This is itself evidence for a broader
  shared-infrastructure point: two independently-reproducible single-model
  recipes (HyenaDNA's and DNABERT-2's) did not combine cleanly on the first
  several attempts even though each works perfectly alone.
- **No labeled downstream task was run in Assignment 5.** Assignment 6
  closes that gap with the linear-probe comparison above, which gives an
  actual performance signal rather than only a well-behavedness check —
  though still with both pretrained backbones frozen (see Known
  limitations).

## Future work

- Jointly fine-tune the bridge's projection layer (and optionally a small
  task head, or HyenaDNA's own layers) against the labeled task end to end,
  rather than probing frozen features.
- Replace the linear-interpolation resampling with exact character-to-token
  alignment (would need a tokenizer that exposes `offset_mapping`, or
  manually re-deriving it from DNABERT-2's BPE merge rules).
- The same script structure generalizes directly to Evo 2 once its
  infrastructure is tractable within a course project's time budget: swap
  `DNABERT2_MODEL_ID`/`DNABERT2_HIDDEN` for Evo 2's checkpoint id and hidden
  size; everything from `resample_to_length` onward is unchanged.
- Extend the probe comparison to additional GenomicBenchmarks tasks beyond
  `dummy_mouse_enhancers_ensembl`, to check whether the bridged
  representation's relative performance is task-specific.

## Troubleshooting

Real gaps found while getting this to run, each worked around in the
scripts rather than just noted here:

**Home directory quota breaks conda env creation, even with other caches
already redirected to scratch.** Setting up the `dna-bridge` env failed
with `OSError: [Errno 122] Disk quota exceeded` despite `HF_HOME`,
`PIP_CACHE_DIR`, and `TMPDIR` already pointing at scratch, because conda's
own package cache (`CONDA_PKGS_DIRS`) defaults to `~/.conda/pkgs`
regardless of those, and had grown to 7.4GB inside a 30GB home quota. Fix:
`export CONDA_PKGS_DIRS=~/scratch/.conda/pkgs` before any `conda create`.

**A conda env is not isolated from `~/.local`'s user-site packages.**
Running the bridge script against a freshly-created, minimal `dna-bridge`
env still pulled in a stray `triton` (from an earlier, unrelated
`pip install --user triton`) whose API didn't match DNABERT-2's bundled
Triton kernel, because Python by default searches `~/.local/lib/python3.X/
site-packages` ahead of nothing distinguishing it from the conda env's own
packages. The same leak silently satisfied `pip install`'s dependency
checks for `huggingface_hub` and `regex` (pip saw them "already installed"
and skipped them), so each surfaced as missing one at a time, in the wrong
order, once the leak was plugged. Fix: `export PYTHONNOUSERSITE=1` before
running anything in a new env meant to be reproducible in isolation.

**Don't assume a submodule exists without checking the source.** The
bridge script's first version added
`backbone.embeddings.position_embeddings(position_ids)` on top of the
projected DNABERT-2 features, by analogy to a typical transformer.
HyenaDNA has no such submodule — `standalone_hyenadna.py`'s
`GPT2Embeddings.__init__` only creates `self.position_embeddings` when
`max_position_embeddings > 0`, and HyenaDNA's config sets it to `0` (Hyena
gets position information implicitly from its convolution filters).
`AttributeError: 'GPT2Embeddings' object has no attribute
'position_embeddings'` caught this immediately on the first live run.

## Handoff for future contributors

- Both scripts are fully self-contained: they reimplement their own
  HyenaDNA/DNABERT-2 loading logic rather than importing from
  `registry/models/hyenadna/vishram1123-genomics/`, specifically so this
  research directory has no dependency on that recipe's PR being merged.
  If both are merged, consider refactoring to share the loading code
  instead of duplicating it.
- `data/example.fasta` is a single short example sequence used only for the
  forward-pass validation in `dnabert2_hyenadna_bridge.py`; the probe script
  reads directly from a cached GenomicBenchmarks directory instead (not
  checked into this repo — see Dataset / model acquisition).
- The two conda envs used across this project's recipes (`hyena-dna` for
  training/inference, `dna-bridge` for this research) are intentionally
  separate; see Dependencies above for why.
- To extend the probe to another GenomicBenchmarks task, point
  `--data-dir` at a different cached task directory with the same
  `{train,test}/{positive,negative}/*.txt` layout — no code changes needed.

## Cleanup

```bash
rm -rf ~/scratch/.conda/envs/dna-bridge
rm -rf ~/scratch/.conda/pkgs
```
