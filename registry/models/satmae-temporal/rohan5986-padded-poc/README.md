# SatMAE Temporal — context-pad crops and a Prithvi-EO probe

Research on top of the inference recipe in
[`../rohan5986-inference-classification/`](../rohan5986-inference-classification/)
([pull request #38](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/38)).
That recipe is not modified here. This directory does not replace the
Foundry root README.

**Status.** Two experiments finished on PACE ICE on 2026-11-22. Context
padding moves a seed-0 500-chip subset from **61.00%** to **65.20%** Top-1
and does not recover the repository **79.99%**. Prithvi-EO-2.0-300M loads
and accepts a 6-band tensor; it rejects a 3-band fMoW JPEG. No co-located
HLS was available, so there is no fused classifier.

## Question

The inference recipe scores reconstructed fMoW chips at **62.60%** Top-1
(job 6197773, n=53,041, 0 missing checkpoint keys) against **79.99%** in
the SatMAE repository and **79.69%** in the paper with no test-time
augmentation. SatMAE never published `*_rgb_crop_0.jpg`. The recipe cut the
JSON box tight. Training followed the fMoW baseline pad. Two questions:

1. If validation chips are rebuilt with that pad and resized to 224×224,
   does Top-1 leave the 61–63% tight-crop plateau, without retraining?
2. Can [Prithvi-EO-2.0-300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M)
   consume those RGB chips, or which input contract is missing?

## What is in this directory

| Path | Role |
|---|---|
| [`scripts/crop_fmow_padded.py`](scripts/crop_fmow_padded.py) | fMoW baseline context pad (`padded_window`, `--pad-context`, `--resize`, `--out-root`) |
| [`scripts/crop_padded.sbatch`](scripts/crop_padded.sbatch) | Write 53,041 padded chips and a seed-0 subset CSV |
| [`scripts/eval_subset_padded.sbatch`](scripts/eval_subset_padded.sbatch) | Score that subset with the inference evaluator |
| [`scripts/compare_pad_classes.py`](scripts/compare_pad_classes.py) | Per-class pad-versus-tight table and figure |
| [`scripts/prithvi_probe.py`](scripts/prithvi_probe.py) | 6-band dummy, 3-band rejection, RGB-repeat negative control |
| [`scripts/prithvi_setup_env.sh`](scripts/prithvi_setup_env.sh) | Torch 2.5 + TerraTorch env on scratch. Do not mix with SatMAE's torch 1.12 |
| [`evidence/padded-context/`](evidence/padded-context/) | Job 7245811 metrics, log, class deltas, figure |
| [`evidence/prithvi-eo/`](evidence/prithvi-eo/) | Jobs 7245812 (name miss) and 7246491 (load ok) |

`padded_window()` copies
[`dataFunctions.py`](https://github.com/fMoW/baseline/blob/master/code/data_ml_functions/dataFunctions.py)
from the fMoW baseline, including `wRatio = box_w / H` and
`hRatio = box_h / W`. Padded chips go to
`$SATMAE_TEMPORAL_WORKDIR/data/padded/` so the tight tree that produced
62.60% stays in place.

The pad and eval jobs call
`satmae_temporal_prepare_csv.py` and `satmae_temporal_evaluate.py` from the
sibling inference directory. They are not copied here.

## Dependencies

PACE ICE, account `coc`, QOS `coc-ice`. VPN to `login-ice.pace.gatech.edu`.
Scratch only (`$HOME/scratch/...`). Home on this account was already near
full.

| Piece | Where | Notes |
|---|---|---|
| SatMAE checkout | `$HOME/scratch/satmae-temporal/SatMAE` @ `0b210ace` | Built by the inference recipe |
| SatMAE env | `$HOME/scratch/envs/satmae-temporal` | Python 3.9, torch **1.12.1+cu113**, timm 0.3.2 |
| Checkpoint | `finetune_fmow_temporal.pth` | SHA-256 `378c590865bb55af777f066da3d3500b4ed10b5c6b0f619b8548a541d84480a1` (Zenodo) |
| fMoW-RGB val | SpaceNet `s3://spacenet-dataset/Hosted-Datasets/fmow/fmow-rgb/val` plus `val_62classes.csv` | Inference recipe download. Do not download train |
| Prithvi env | `$HOME/scratch/envs/prithvi-eo` | Python 3.11, torch **2.5.1+cu121**, TerraTorch **1.2.11** |

If `conda` is already on PATH, do not `module load anaconda3`. That clash
breaks torch import.

## How to run

Clone so this directory and the inference recipe are siblings. Upstream
`main` does not contain the inference scripts until #38 merges; until then,
check out that branch's
`registry/models/satmae-temporal/rohan5986-inference-classification/`
next to this folder. Build the SatMAE env, weights, and val imagery by
following that recipe's README before the jobs below.

```bash
ssh login-ice.pace.gatech.edu
cd ~/scratch/cybershuttle-ai4science-foundry/registry/models/satmae-temporal/rohan5986-padded-poc
export SATMAE_TEMPORAL_WORKDIR="$HOME/scratch/satmae-temporal"
mkdir -p logs

# Wait for COMPLETED / 0:0 after each sbatch:
#   sacct -j <jobid> -n -X -o State,ExitCode

sbatch scripts/crop_padded.sbatch            # coc-cpu
sbatch scripts/eval_subset_padded.sbatch     # coc-gpu, 1x L40S
sbatch scripts/prithvi_setup_env.sbatch      # coc-cpu, separate prefix
sbatch scripts/prithvi_probe.sbatch          # coc-gpu, any 1 GPU
```

Copy new `metrics.json` / `evidence.json` from
`$SATMAE_TEMPORAL_WORKDIR/results/` into `evidence/` if you rerun.
Weights, JPEGs, and conda prefixes stay on scratch.

Full padded validation was not run. To run it, point the evaluator at
`$SATMAE_TEMPORAL_WORKDIR/data/padded/val_prepared.csv` with no
`--eval-csv` subset (same flags as the inference full job) and expect on
the order of two GPU-hours from the 500-chip timing. The subset already
shows padding alone is not 79.99%.

Class figure, from a machine that has the two metrics files:

```bash
python scripts/compare_pad_classes.py
```

## Results

Same checkpoint, same seed-0 stratified 500-row draw, same evaluator.
Only the JPEG window changed.

| Crop | Job | n | Top-1 | Top-5 |
|---|---|---|---|---|
| Tight JSON box | 6197584 | 500 | 61.00% | 77.80% |
| fMoW baseline pad + 224 | 7245811 | 500 | **65.20%** | **84.60%** |
| Full tight val | 6197773 | 53,041 | 62.60% | 79.77% |
| Repository / paper, no TTA | — | — | 79.99% / 79.69% | — |

Job 7245680 (`coc-cpu`, 00:08:00, exit 0:0) wrote 53,041 padded chips, 0
missing, `pad=True resize=224`. Job 7245811: missing keys 0, unexpected 0,
torch 1.12.1+cu113, NVIDIA L40S, peak GPU 2.05 GB, eval runtime 55.3 s.

**+4.2 Top-1 / +6.8 Top-5** on the subset. Still **14.8 points** under
79.99%. Across 62 classes: **25 up, 22 down, 15 unchanged**. About eight
examples per class, so the per-class numbers are directional. Largest
gains: `multi-unit_residential` 0→0.625, `car_dealership` 0.375→1.0,
`police_station` 0→0.50. Largest drops: `nuclear_powerplant` 0.625→0,
`airport` 0.625→0.25, `solar_farm` 0.875→0.50. Figure:
[`evidence/padded-context/pad_vs_tight.png`](evidence/padded-context/pad_vs_tight.png).

Prithvi, separate prefix:

| Stage | Job | Resources | State |
|---|---|---|---|
| Env | 7245699 | `coc-cpu` | COMPLETED 0:0 |
| Probe, HF card id `prithvi_eo_v2_300m` | 7245812 | 1× L40S | FAILED 1:0 |
| Probe, `terratorch_prithvi_eo_v2_300` | 7246491 | 1× V100 | COMPLETED 0:0 |

TerraTorch 1.2 registers `terratorch_prithvi_eo_v2_300`, not the Hugging
Face card id. Job 7246491 loaded **303,886,336** parameters.

| Step | Shape | Accepted | Token mean |
|---|---|---|---|
| Dummy HLS | `(1,6,1,224,224)` | yes | −1057 |
| 3-band RGB | `(1,3,1,224,224)` | **no** | `Conv3d` weight `[1024, 6, 1, 16, 16]` |
| RGB repeated, JPEG 0–255 | `(1,6,1,224,224)` | yes, not HLS | −66 |
| RGB repeated, scaled | `(1,6,1,224,224)` | yes, not HLS | −746 |

Chip `crop_field_1021_0_rgb_crop_0.jpg` was JPEG 6–236. A 6-channel tensor
is not an HLS observation: no NIR/SWIR, wrong ground sample distance,
wrong radiometry. Output means differ by hundreds between the legal dummy
and either RGB-repeat.

## Limitations

- Full padded validation was not run. The subset is the same draw as the
  tight 61.00% number, which is enough to reject "padding recovers 79.99%,"
  and not enough to publish a new full-val accuracy.
- Per-class rates use about eight chips. A single miss moves a class by
  ~0.12.
- The pad matches the public fMoW baseline, including its width/height
  ratio swap. SatMAE may have used a different buffer, JPEG quality, or
  `RandomCrop` at eval. Those were not swept.
- Prithvi was not trained or scored on fMoW labels. No HLS tile was pulled
  for an fMoW site. RGB-repeat is a negative control.
- Torch 1.12 and torch 2.5 cannot share a prefix.
- L40S can stay `PENDING (Resources)`. The probe sbatch asks for
  `--gres=gpu:1`, which scheduled a V100. No AMD GPU for these CUDA stacks.

## Continuing this

The useful next run is full padded val, same evaluator, `data/padded/`,
compared with 62.60%. A shared land-use head needs HLS for the same fMoW
AOIs plus a 62-way adapter on a frozen Prithvi encoder. Channel-repeat is
not that adapter.
