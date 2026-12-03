# SatMAE spectral-band robustness experiment (Assignment 5)

**Status as of 2026-11-14: complete.** Slurm job **7067996** ran all 7
conditions on the full 84,939-image fMoW-Sentinel validation split on one
NVIDIA L40S (PACE ICE `coc-gpu`), completing in 33m52s with 0 missing / 0
unexpected checkpoint keys and a baseline top-1 (62.65%) that exactly
reproduces the Assignment 2/4 result. See "Actual observed results" (§7)
for the full measured table, `results/robustness_summary.csv` /
`robustness_results.json` for the source data, and
`results/robustness_comparison.png` for the comparison figure.

## 1. Research objective and hypothesis

**Research question:** How does the performance of SatMAE's fine-tuned
ViT-Base `group_c` land-use classifier change when selected Sentinel-2
spectral bands are masked (set to a neutral/absent value) or corrupted
(controlled Gaussian noise added)?

**Hypothesis:** Performance will degrade unevenly across spectral groups,
because SatMAE's `group_c` architecture tokenizes Sentinel-2 bands into
three independent channel groups — visible+NIR, red-edge, and SWIR — each
through its own patch-embedding stream (see
[`registry/models/earth-science/satmae/model.yaml`](../../registry/models/earth-science/satmae/model.yaml),
`architecture.channel_groups`). Visible/NIR bands carry most of the
spectral signal land-use classifiers typically rely on (spectral shape,
vegetation/built-up contrast), so we expect masking/corrupting that group
to hurt accuracy the most, with SWIR and red-edge groups mattering less.

This builds directly on the verified Assignment 2/4 inference pipeline
(same checkpoint, same 62-class fMoW-Sentinel validation labels, same
preprocessing) — see
[`registry/models/earth-science/satmae/README.md`](../../registry/models/earth-science/satmae/README.md)
for how that baseline (62.65% top-1 on the full 84,939-image val split) was
established and verified.

## 2. Dataset source and access method

No new download was needed. The full fMoW-Sentinel **validation** split
(92,263 extracted `.tif` files, of which `val.csv` references 84,939;
7.8 GB on disk) and the `finetune-vit-base-e7.pth` checkpoint from the
Assignment 2/4 work were still present on PACE ICE storage from that prior
run (originally downloaded per
[`scripts/satmae_download_data.sh`](../../scripts/satmae_download_data.sh)
from the Stanford Digital Repository,
[DOI 10.25740/vg497cb6002](https://doi.org/10.25740/vg497cb6002)). This was
confirmed by inspection before writing any code — see git history for this
branch. Labels are the same 62 fMoW land-use categories the checkpoint was
fine-tuned on, so accuracy is directly comparable to the Assignment 2/4
baseline with no domain shift.

## 3. Dependencies and environment setup

Identical to the Assignment 2/4 pipeline — no new dependencies:

- Conda env `~/scratch/envs/satmae` (Python 3.9, `pytorch==1.12.1`,
  `cudatoolkit=11.3`, `torchvision==0.13.1`, `timm==0.3.2`, `rasterio==1.3.6`;
  see [`scripts/satmae_environment.yml`](../../scripts/satmae_environment.yml)).
- Upstream `sustainlab-group/SatMAE` checkout at the pinned commit used by
  Assignment 2 (`0b210aceb37a14bbbd897110db5b104b3271d818`), imported for its
  `models_vit_group_channels.py` and `util/datasets.py` (this experiment adds
  no changes to that checkout — it only subclasses
  `SentinelIndividualImageDataset` from this repo's own code, see
  [`run_robustness_eval.py`](run_robustness_eval.py)).
- Georgia Tech PACE ICE: Slurm account `coc`, partition `coc-gpu`, QOS
  `coc-ice`, 1x NVIDIA L40S (`--gres=gpu:l40s:1`; the partition also has A100
  and ROCm-only MI210 nodes, so the GPU type must be requested explicitly).

## 4. Required storage and compute resources

- Storage: none beyond what Assignment 2/4 already used (checkpoint ~1 GB,
  val split 7.8 GB, all reused in place).
- Compute: the existing full-val baseline evaluation runs in well under 5
  minutes on one L40S (observed: 271.7s for all 84,939 images, job 6115115 in
  the Assignment 2 run). This experiment runs 7 conditions (1 baseline + 3
  masking + 3 noise, see §5) over the same full split, so total GPU time is
  on the order of 25–45 minutes, requested as a single `--time=02:00:00` job
  for margin.

## 5. Step-by-step execution instructions

All paths are configurable via environment variables; nothing in the code
or Slurm script hardcodes a username or absolute path. Submit from the
foundry repo root on PACE ICE:

```bash
ssh login-ice.pace.gatech.edu
cd cybershuttle-ai4science-foundry
mkdir -p logs experiments/satmae-robustness/results

# Point at wherever your Assignment 2/4 data, weights, and SatMAE checkout
# actually live. Defaults (if unset) are $SATMAE_WORKDIR/{data,weights,SatMAE}
# with SATMAE_WORKDIR=~/scratch/satmae, matching scripts/satmae_evaluate.py.
export SATMAE_DATA_ROOT=/path/to/your/satmae/data
export SATMAE_CSV=/path/to/your/satmae/data/val_prepared.csv
export SATMAE_CHECKPOINT=/path/to/your/satmae/weights/finetune-vit-base-e7.pth
export SATMAE_REPO=/path/to/your/SatMAE   # upstream checkout

sbatch experiments/satmae-robustness/slurm/robustness_eval.sbatch
```

For a quick smoke test before committing to the full run, set
`SATMAE_ROBUSTNESS_LIMIT` (rows per condition) and a separate output dir:

```bash
export SATMAE_ROBUSTNESS_LIMIT=50
export SATMAE_ROBUSTNESS_OUT_DIR=experiments/satmae-robustness/results/smoke
sbatch experiments/satmae-robustness/slurm/robustness_eval.sbatch
```

`run_robustness_eval.py` can also be run directly on a GPU compute node
(e.g. inside an `srun --pty` session) with the same `--csv`, `--data-root`,
`--checkpoint` flags the sbatch script passes.

### Experimental conditions

Defined in `run_robustness_eval.py::default_conditions()`, all evaluated on
the **same** images, labels, and row order (CSV sorted by
`[category, location_id, timestamp]`, `shuffle=False`), against the
**same** unmodified checkpoint:

| Condition | Type | Spectral group affected | Perturbation |
| --- | --- | --- | --- |
| `baseline` | baseline | — | none |
| `mask_visible_nir` | mask | B02, B03, B04, B08 | raw pixels -> per-band raw mean |
| `mask_red_edge` | mask | B05, B06, B07, B8A | raw pixels -> per-band raw mean |
| `mask_swir` | mask | B11, B12 | raw pixels -> per-band raw mean |
| `noise_visible_nir_s3` | noise | B02, B03, B04, B08 | + N(0, 3·σ_band) |
| `noise_red_edge_s3` | noise | B05, B06, B07, B8A | + N(0, 3·σ_band) |
| `noise_swir_s3` | noise | B11, B12 | + N(0, 3·σ_band) |

See [`band_config.py`](band_config.py) for the exact raw Sentinel-2 band
index -> name mapping and the derivation of these three groups from
`model.yaml`'s `channel_groups`.

**Where perturbation happens in the pipeline, and why it's not an arbitrary
zero:** both masking and noise are applied to the raw (h, w, 13) image
array returned by `rasterio`, *before* `SentinelNormalize` (which subtracts
the per-band training mean and divides by the per-band training std) and
before the 3 atmospheric bands are dropped. Masking sets a band's raw
pixels to that band's own raw training mean, so after normalization the
masked channel becomes exactly `(mean - mean) / std == 0` — a neutral,
in-distribution "no information" value, not a physically meaningless raw
zero (zero raw reflectance would be far outside the training distribution
and would not actually test "missing band" robustness, just "garbage
input" robustness). Noise is added in raw physical units with per-pixel
sigma scaled by that band's own raw training std, so "1 sigma" and "3
sigma" have a consistent, interpretable meaning across bands with very
different raw value ranges (e.g. B02 vs B8A).

Noise is seeded deterministically per dataset row (`base_seed + row_index`,
`--seed 0` by default), so results are exactly reproducible across reruns
regardless of batch size or DataLoader worker count.

## 6. Expected output files

Under `--out-dir` (default `experiments/satmae-robustness/results/`):

- `robustness_results.json` — full per-condition metrics (n_images, top1,
  top5, mean confidence, agreement with baseline, confidence change vs
  baseline, runtime) plus a `provenance` block (git commit of this repo and
  of the upstream SatMAE checkout, checkpoint path, checkpoint missing/
  unexpected key counts, torch/CUDA versions, hostname, GPU name, seed).
- `robustness_summary.csv` — the same per-condition metrics flattened to one
  row per condition, for quick plotting/spreadsheet use.

Under `logs/` (Slurm job logs, same convention as the Assignment 2 scripts):
`satmae_robustness_<jobid>.out/.err`, `_nvidia-smi.txt`, `_versions.txt`,
`_walltime.txt`, `_sacct.txt`.

A comparison figure (`results/robustness_comparison.png`) is generated from
`robustness_summary.csv` by `plot_results.py` — see below.

## 7. Actual observed results

**Job 7067996 completed successfully** on PACE ICE (`coc-gpu`, 1x NVIDIA
L40S, node `atl1-1-03-004-23-0`) on 2026-11-14, 22:18:26–22:52:18 EST
(33m52s wall time). All 7 conditions ran on the **full fMoW-Sentinel
validation split — all 84,939 images**, not a subset; a smaller subset was
never actually needed once the GPU allocation came through. Checkpoint
loaded with **0 missing / 0 unexpected keys**. Source data:
`results/robustness_results.json` (full provenance block: git commit
`446e24e`, upstream SatMAE commit `0b210ace`, checkpoint path, seed,
torch/CUDA versions) and `results/robustness_summary.csv`.

| Condition | n_images | Top-1 | Top-5 | Agreement w/ baseline | Mean confidence | Δ confidence vs. baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 84,939 | **62.65%** | 85.79% | 100.00% | 0.566 | — |
| mask_visible_nir | 84,939 | 13.76% | 35.74% | 15.25% | 0.505 | −0.061 |
| mask_red_edge | 84,939 | 43.27% | 73.48% | 53.62% | 0.370 | −0.196 |
| mask_swir | 84,939 | 42.98% | 70.18% | 51.60% | 0.371 | −0.194 |
| noise_visible_nir_s3 | 84,939 | 29.38% | 56.38% | 34.06% | 0.290 | −0.276 |
| noise_red_edge_s3 | 84,939 | 56.00% | 81.43% | 71.88% | 0.457 | −0.109 |
| noise_swir_s3 | 84,939 | 50.01% | 77.32% | 62.49% | 0.431 | −0.135 |

Baseline top-1 (62.65%) exactly reproduces the Assignment 2/4 full-val
result (job 6115115), confirming this run used the identical checkpoint,
data, and preprocessing. See `results/robustness_comparison.png` for the
comparison figure (generated by `plot_results.py` from the real
`robustness_summary.csv` above, no synthetic data).

### Interpretation

The hypothesis is **strongly confirmed, with a clear ranking**: the model's
visible+NIR channel group (B02/B03/B04/B08) is by far the most important.
Masking it alone collapses top-1 accuracy from 62.65% to **13.76%** (a 48.9
point drop) and prediction agreement with baseline to just 15.25% — the
model is essentially making different decisions on 85% of images once that
one group is gone. Masking red-edge or SWIR instead costs roughly 19-20
points of top-1 (to ~43%) and preserves ~52-54% prediction agreement — real
damage, but far less catastrophic. The same ordering holds for additive
noise (3σ): visible+NIR noise is the most damaging (29.38% top-1, -33.3 pts
from baseline) while red-edge/SWIR noise is comparatively mild (56.00% /
50.01%). As expected, noise (which preserves some of the original signal
under a corrupting overlay) is consistently less damaging than full masking
(which removes it to the normalized-mean value) for the same spectral
group, in every one of the three groups.

### Execution history (for transparency)

- Job **7062400** (10-condition version, `--limit 50` smoke test): queued
  for a long time on `coc-gpu`, cancelled before it ran (superseded by a
  full-split submission instead of running the smoke test to completion).
- Job **7065874** (10-condition version, full val split): queued, cancelled
  before running when the condition count was trimmed to 7 (see §5).
- Job **7066507** (7-condition version, full val split, first submission):
  **started running** (confirmed via the Slurm prolog and a live
  `nvidia-smi` showing the allocated L40S), but failed immediately —
  `conda: command not found`. The `coc-gpu` compute node's non-interactive
  shell does not have conda on `$PATH` by default; it requires
  `module load anaconda3` first, which was missing from
  `slurm/robustness_eval.sbatch`. **Fixed** by adding `module load
  anaconda3 || true` before `conda info --base` in the sbatch script.
- Job **7067996** (7-condition version, full val split, with the conda fix):
  **completed successfully** (see above). This is the source of every
  number in this section.

## 8. Limitations and known issues

- **Only one checkpoint, one architecture.** These results characterize the
  specific released `finetune-vit-base-e7.pth` ViT-Base `group_c` weights,
  not SatMAE in general; a ViT-Large or temporal variant could respond
  differently.
- **Synthetic perturbations, not real sensor failure.** Real missing-band
  scenarios (sensor dropout, cloud contamination, atmospheric correction
  failure) are not perfectly captured by mean-substitution masking or i.i.d.
  Gaussian noise; this is a controlled proxy for "how much does the model
  rely on this spectral information," not a simulation of a specific
  real-world failure mode.
- **Noise model is simple.** Real multispectral noise is often spatially
  and spectrally correlated (e.g. haze, sensor striping); i.i.d. per-pixel
  Gaussian noise is a standard but simplified corruption model.
- **Group-level, not band-level, resolution.** Perturbing whole channel
  groups (as the architecture itself defines them) is the most
  mechanistically meaningful granularity for this model, but it cannot
  attribute sensitivity to any single band within a group.
- **Single random seed.** One noise seed per condition; no variance
  estimate across repeated noise draws.

## 9. Future research directions

- Per-band (not per-group) masking/noise sweeps, to see whether sensitivity
  within a group is uniform or dominated by one band (e.g. NIR within
  visible+NIR).
- Spatially correlated or cloud-shaped noise/masking, closer to real sensor
  failure modes than i.i.d. Gaussian noise.
- Repeating the same protocol on the ViT-Large checkpoint and/or the
  temporal SatMAE variant to see whether robustness patterns are
  architecture-specific or general to SatMAE pretraining.
- Fine-tuning (or lightly adapting) the model with band dropout during
  training, then re-running this same robustness evaluation to measure
  whether robustness training actually closes the gap this experiment
  measures.

## Reproducibility notes

- Git commit of this repo and of the upstream SatMAE checkout at evaluation
  time are recorded automatically in `robustness_results.json["provenance"]`.
- Checkpoint SHA-256:
  `3a65b5974f2afefba4aab6fa78b878188ad97b841781325b092981815b2f96e1`
  (same checkpoint as Assignment 2/4; see
  [`registry/models/earth-science/satmae/model.yaml`](../../registry/models/earth-science/satmae/model.yaml)).
- `model.eval()` + `torch.no_grad()` throughout; `torch.manual_seed`/
  `np.random.seed` set from `--seed` (default 0); noise additionally seeded
  per-row for determinism independent of batch size/worker count;
  `shuffle=False` and identical CSV row order across every condition.

## Assignment 6: Noise Severity Analysis

This experiment extends Assignment 5 by evaluating Gaussian
noise at scales of 1.0, 2.0, and 3.0 across all spectral groups.

The first 10,000 validation images were evaluated under 13
conditions using identical model weights and seed 0.

### Results

| Spectral group | Masked | Noise s1 | Noise s2 | Noise s3 |
|---|---:|---:|---:|---:|
| Visible/NIR | 8.72% | 18.87% | 30.80% | 37.02% |
| Red-edge | 49.87% | 60.98% | 62.32% | 62.26% |
| SWIR | 44.91% | 53.41% | 51.37% | 50.57% |

Baseline: 66.48% top-1 and 87.74% top-5.

Visible/NIR was the most sensitive group. Its accuracy
unexpectedly increased with noise severity but remained
below baseline. Red-edge was relatively stable, while
SWIR accuracy gradually declined.

### Reproduction

Follow the original environment and dataset setup above.

From the repository root, run:

    mkdir -p logs
    export SATMAE_ROBUSTNESS_LIMIT=10000
    export SATMAE_ROBUSTNESS_OUT_DIR=experiments/satmae-robustness/results/assignment6
    sbatch experiments/satmae-robustness/slurm/robustness_eval.sbatch

Set SATMAE_DATA_ROOT and SATMAE_CSV to the dataset location
if it differs from the default location.

### Execution Evidence

- Slurm job: 7513539
- Date: December 3, 2026
- GPU: NVIDIA L40S
- Status: COMPLETED (exit code 0:0)
- Job duration: 10 minutes and 18 seconds
- Total image evaluations: 130,000
- Missing checkpoint keys: 0
- Unexpected checkpoint keys: 0

Results: results/assignment6/
Execution evidence: logs/ (job 7513539)

### Limitations and Future Work

The first 10,000 validation rows may not represent the full
dataset distribution. Comparisons use the subset baseline.

Gaussian noise is synthetic and does not necessarily reflect
physical sensor corruption. Only one seed and checkpoint
were evaluated.

Future work includes stratified sampling, multiple seeds,
per-class analysis, realistic sensor corruption, and
spectral channel dropout during fine-tuning.
