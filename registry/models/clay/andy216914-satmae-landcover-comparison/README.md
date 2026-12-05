# Clay v1.5 vs. SatMAE on Sentinel-2 land cover (EuroSAT)

**Research experiment (VIP Assignments 5–6). Status: complete.** Every result
below comes from runs on PACE ICE whose logs are in [`results/logs/`](results/logs/).
The experiment builds on the verified Clay inference recipe in
[`../andy216914-embedding-inference/`](../andy216914-embedding-inference/)
(pull request #36), whose environment, checkpoint and model loader it reuses.
It is research code, not a production recipe.

## Contents

1. [Questions](#1-questions)
2. [Design](#2-design)
3. [Layout](#3-layout)
4. [Requirements and data](#4-requirements-and-data)
5. [Running it](#5-running-it)
6. [Results](#6-results)
7. [Status and limitations](#7-status-and-limitations)
8. [For future contributors](#8-for-future-contributors)
9. [Credits and references](#9-credits-and-references)

## 1. Questions

Clay is a general-purpose embedding model meant to be used frozen, for any
sensor, and it can take where and when an image was taken as extra inputs.
SatMAE is a masked autoencoder pretrained only on Sentinel-2. Neither model was
trained on EuroSAT. The experiment asks four questions:

1. **Comparison** (Assignment 5). Do frozen Clay embeddings support Sentinel-2
   land-cover classification, how do they compare with SatMAE's under an
   identical protocol, and do the two carry complementary information?
2. **Band order** (Assignment 5). The two models' official EuroSAT code
   disagree on the band order inside EuroSAT's files. Which order is correct,
   and what does the wrong one cost?
3. **Labels** (Assignment 6). Labels are the costly part of a land-cover map.
   Does Clay's lead hold when only 1–50% of the training labels exist?
4. **Location** (Assignment 6). In questions 1–3 Clay received zeros for its
   location input, as in Clay's own EuroSAT code. Does the real location change
   its accuracy?

Short answers (details in Section 6):

1. Yes. Clay reaches 97.8% test accuracy, SatMAE 94.4%; Clay is ahead in every
   class, and joining the two adds nothing significant.
2. TorchGeo's order is correct. SatMAE's code silently misassigns three bands,
   and its accuracy does not reveal the error.
3. Clay's lead grows as labels shrink: +3.0 points with all labels, +13.8 with 1%.
   Clay with 5% of the labels matches SatMAE with all of them.
4. No. The real location changes Clay's accuracy by 0.1 point (not
   significant). But the location alone predicts 76.5% of the test labels,
   because EuroSAT's random split puts test images next to training images.

## 2. Design

A *linear probe* is a simple classifier (here, logistic regression) trained on
top of frozen features. It measures how much class information the features
already hold, without changing the model. Every comparison below uses the same
probe, so differences come from the features.

| Element | Choice |
|---|---|
| Data | EuroSAT, all 13 Sentinel-2 bands: 27,000 images of 64 × 64 px, 10 classes. TorchGeo's copy, pinned revision, sha256-checked |
| Split | The standard split files of Neumann et al. (2019), as distributed by TorchGeo (train 16,200, validation 5,400, test 5,400), sha256-checked. They assign tiles at random |
| Band order | Measured from the data (`scripts/prepare_eurosat.py`): the cirrus band B10 is nearly zero, so its position identifies the layout; B8A's correlation with B08 confirms it. Written to `results/band_order.json` |
| Shared input | All images packed into one array file that both models read |
| Clay | v1.5 checkpoint, loaded with the inference recipe's `load_encoder`. Clay's own EuroSAT settings (commit `f14e698`): bands B02–B08, B8A, B11, B12; sentinel-2-l2a normalization; their wavelengths; 10 m; zeros for time and location; 64 × 64 input. Feature: class token |
| SatMAE | Pretrained group-channel ViT-Large (`pretrain-vit-large-e199.pth`, Zenodo 7338613), code at `0b210ace`. SatMAE's own EuroSAT evaluation transform: normalize, resize to 109, center-crop 96, drop B01/B09/B10, three band groups. Feature: average of the patch tokens. Loading is checked: only one zero-initialized tensor may be missing |
| Probe | Standardized features, logistic regression; C ∈ {0.01, 0.1, 1, 10} chosen on validation; test split used once |
| Compared (Q1, Q2) | Majority class; spectral statistics (mean and std of the 10 bands); Clay; SatMAE; Clay + SatMAE concatenated. Secondary: the other pooling of each model. Band order: SatMAE with the order its published code assumes |
| Labels (Q3) | Class-stratified samples of 1, 2, 5, 10, 25 and 50% of the training split, 10 random draws each, plus 100%. C is chosen on the same fraction of the validation split, so the label budget also covers model selection. The test split stays whole. Every model sees the same draw, so the comparison is paired |
| Location (Q4) | Each image's location read from its GeoTIFF and given to Clay as [sin lon, cos lon, sin lat, cos lat] of the image center, the encoding that reproduced Clay's published embeddings in the inference recipe. Three versions of Clay's features: zeros (as in Q1–Q3), real, and shuffled (real locations given to the wrong images). Time stays zero: EuroSAT has no dates |
| Location only | No image at all: the class of the nearest training images on the map (k chosen on validation), and the distance from each test image to its nearest training image |
| Reported | Test accuracy with 95% bootstrap intervals, macro-F1, per-class accuracy, confusion matrices; exact McNemar tests on paired predictions; for Q3, mean and spread over the draws and an exact sign test |

**Why the shuffled control.** Clay's training set time and location to zero
together for 20% of its images (`claymodel/datamodule.py`), so zeros mean "no
metadata", a mode Clay knows. A real location with time zero is a mix Clay
never saw in training. Any change could come from that mix rather than from
geography. The shuffled version has the same mix but the wrong place, so
comparing real with shuffled isolates what the correct location adds.

## 3. Layout

```
config.sh          paths, pinned URLs and checksums; sources the Clay recipe's settings
run_all.sh         one command: checks prerequisites, picks a GPU, submits jobs 1-6 (or 5-6)
env/               SatMAE environment (Python 3.9, torch 1.12.1, timm 0.3.2)
jobs/              1_prepare_data, 2_setup_satmae (CPU)     3_extract_features (GPU)
                   4_linear_probe (CPU)                      5_clay_location (GPU)
                   6_followup_probes (CPU)
scripts/           prepare_eurosat.py    pack EuroSAT, measure the band order         job 1
                   embed_clay.py         Clay features; --latlon zeros|real|shuffled  jobs 3, 5
                   embed_satmae.py       SatMAE features, both band orders            job 3
                   linear_probe.py       the probe and the main comparison            job 4
                   locate_eurosat.py     each image's longitude/latitude              job 5
                   label_efficiency.py   the probe with 1-100% of the labels          job 6
                   location_probe.py     Clay with and without its location           job 6
results/           tables (.md), metrics (.json), test predictions (.csv), figures/, logs/
```

Large files stay in `$CLAY_WORKDIR/satmae-landcover/` on scratch: `data/`
(EuroSAT and the packed arrays), `envs/satmae`, `SatMAE/` (code),
`weights/` (SatMAE checkpoint) and `embeddings/` (one `.npz` of features per
model and setting).

## 4. Requirements and data

**Cluster and account.** A PACE ICE account. The jobs use Slurm account `coc`,
QOS `coc-ice` and partitions `coc-cpu` / `coc-gpu` (the College of Computing
course defaults). Other accounts set the same variables as the Clay recipe
(`SBATCH_ACCOUNT`, `SBATCH_QOS`, `CLAY_CPU_PARTITION`, `CLAY_GPU_PARTITION`;
Section 5.3 of its README). The GPU jobs need one NVIDIA GPU; the reference
runs used a V100 (job 3) and an L40S (job 5).

**Software.** Nothing is installed by hand.

- Clay: the inference recipe's conda environment (Python 3.11.17, torch
  2.4.0+cu121, 106 pinned packages) and checkpoint. `run_all.sh` reuses them
  or submits the recipe's own setup jobs. The scripts added in Assignment 6
  use only packages already in this environment (rasterio, pyproj, shapely,
  scikit-learn, scipy, joblib, matplotlib).
- SatMAE: built by job 2 from `env/` (Python 3.9, torch 1.12.1+cu113,
  torchvision 0.13.1, timm 0.3.2 with a one-line patch), with SatMAE's code
  at commit `0b210ace` and the pretrained checkpoint from Zenodo record
  7338613 (md5-checked).

**Data.** EuroSAT (Helber et al., 2019) with all 13 bands: 27,000 GeoTIFFs
of 64 × 64 px in 10 classes, from TorchGeo's copy on Hugging Face pinned to
revision `1ce6f1bf`, with the standard split files. Job 1 downloads
everything and checks each file's sha256 against `config.sh`; nothing is
downloaded by hand. Every file is georeferenced (UTM zones 27N–36N) but
carries no acquisition date.

**Scratch space.** Under `$CLAY_WORKDIR` (default `~/scratch/clay`): the Clay
setup (15 GiB, see the recipe), the EuroSAT archive (2.1 GB) and its unpacked
files (about 2.9 GB), the packed array (2.9 GB), the SatMAE checkpoint
(3.9 GB) and environment, and the features (211 MiB per file). The ICE scratch
quota is 300 GB.

## 5. Running it

### 5.1 Get the code

On ICE (`ssh <gt-username>@login-ice.pace.gatech.edu`, on campus or through
the GT VPN):

```bash
git clone --branch clay-satmae-landcover-comparison https://github.com/Andy216914/cybershuttle-ai4science-foundry.git ~/clay-poc
cd ~/clay-poc/registry/models/clay/andy216914-satmae-landcover-comparison
```

Run every command from this folder: the jobs find their files relative to it.

### 5.2 Submit

```bash
bash run_all.sh        # everything: jobs 1-6
bash run_all.sh 5      # only jobs 5-6, when jobs 1-4 already ran for this CLAY_WORKDIR
```

`run_all.sh` checks that the Clay setup exists (and submits the recipe's setup
jobs if not), asks Slurm which of L40S, A100 or V100 would start first
(`POC_GPU=l40s bash run_all.sh` chooses yourself), submits the jobs as a
dependency chain and returns. With `5` it first checks that the outputs of
jobs 1–4 are still on scratch and stops with a clear message if not. It
prints the job IDs and saves them, with the code version, in
`results/logs/run_all-<date>.txt`. Run it once; a second call starts a second
chain.

| Job | Resources | Time (reference run) | What it does | Main outputs in `results/` |
|---|---|---|---|---|
| 1 `prepare_data` | CPU, 4 cores, 32 GB | 4:42 | download and check EuroSAT, measure the band order, pack the arrays | `band_order.json` |
| 2 `setup_satmae` | CPU, 4 cores, 16 GB | 18:07 | SatMAE code, environment, checkpoint (download limited by Zenodo) | `satmae_pip_freeze.txt` |
| 3 `extract_features` | 1 GPU, 48 GB | 30:33 (V100) | Clay and SatMAE features for all 27,000 images | `*_features_run.json` |
| 4 `linear_probe` | CPU, 24 cores, 64 GB | 1:53 | the main comparison (Q1, Q2) | `results_table.md`, `metrics.json`, `test_predictions.csv`, figures |
| 5 `clay_location` | 1 GPU, 32 GB | 15:55 (L40S) | each image's location; Clay with real and shuffled locations | `locations.json`, `clay_location*_features_run.json`, map |
| 6 `followup_probes` | CPU, 24 cores, 64 GB | 3:14 | label efficiency (Q3) and location (Q4) | `label_efficiency.*`, `location.*`, figures |

Order: job 3 waits for jobs 1 and 2, job 4 for job 3, job 5 for job 1, and
job 6 for jobs 4 and 5.

### 5.3 Watch and check

```bash
squeue -u $USER                                   # PD = waiting, R = running; empty when all are done
grep "COMPLETED  end=" results/logs/poc-*-<jobid>.out   # a finished job prints "== ... COMPLETED  end=<time>"
cat results/results_table.md results/label_efficiency.md results/location.md
grep -A3 '"matches_job4"' results/label_efficiency.json results/location.json
```

A job's `.err` log is empty when it succeeds. `matches_job4` compares the
follow-up scripts with job 4: at 100% of the labels they rerun job 4's probe,
and `true` means the same test accuracy. Clay has matched in every run so
far; SatMAE and the spectral statistics can differ by a few tenths of a point
on another compute node (Section 6.5).

### 5.4 Copy the results to your computer

From a terminal on your own computer (not on ICE):

```bash
scp -r <gt-username>@login-ice.pace.gatech.edu:clay-poc/registry/models/clay/andy216914-satmae-landcover-comparison/results ./results-from-ice
```

### 5.5 Updating the clone after a run

A run writes into `results/`, which also holds the committed copies. If
`git pull` then stops because local result files would be overwritten, keep a
copy and reset the folder before pulling again:

```bash
cp -r results ~/results-backup
git checkout -- results && git clean -fd -- results
git pull
```

## 6. Results

Jobs 1–4 ran on 2026-11-22 (jobs 1–3 at commit `2d29fa7`, job 4 at
`d70ff58`); jobs 5–6 ran on 2026-12-05 at commit `5b36a81`. Every job log is in
`results/logs/`; the error logs are empty except the cancellation notice of the
first try of job 4 (Section 6.5).

### 6.1 Band order (Q2)

From `results/band_order.json`. The darkest band (mean 12 DN, the cirrus band
B10) is at file index 9, and the band at index 12 correlates 0.998 with B08.
So TorchGeo's copy stores B8A last, as TorchGeo says, and Clay's EuroSAT code
reads it correctly. SatMAE's EuroSAT code assumes B8A is ninth (its
normalization constants put the near-zero cirrus mean at index 10). On this
copy it therefore feeds B09 where B8A belongs, B12 where B11 belongs and B8A
where B12 belongs, and never sees B11. Nothing fails or warns.

### 6.2 Clay vs. SatMAE with all labels (Q1)

Test split, 5,400 images (`results/results_table.md`, `results/metrics.json`):

| Features | Dim | Best C | Test accuracy [95% CI] | Macro-F1 |
|---|---|---|---|---|
| Majority class | – | – | 0.103 [0.095, 0.111] | 0.019 |
| Spectral statistics | 20 | 10 | 0.876 [0.868, 0.885] | 0.871 |
| **Clay v1.5** (class token) | 1,024 | 0.01 | **0.978** [0.974, 0.982] | 0.977 |
| **SatMAE** (patch average) | 1,024 | 10 | **0.944** [0.938, 0.950] | 0.942 |
| Clay + SatMAE | 2,048 | 0.01 | 0.980 [0.976, 0.984] | 0.979 |
| Clay, patch average | 1,024 | 0.1 | 0.977 [0.973, 0.981] | 0.976 |
| SatMAE, class token | 1,024 | 1 | 0.946 [0.940, 0.952] | 0.943 |
| SatMAE, published band order | 1,024 | 1 | 0.951 [0.945, 0.956] | 0.948 |

Paired McNemar tests on the same test images (images only A gets right vs.
only B): Clay vs. SatMAE 241 vs. 59 (p = 3 × 10⁻²⁷); Clay + SatMAE vs. Clay
26 vs. 15 (p = 0.12); SatMAE, correct vs. published band order 122 vs. 159
(p = 0.03, not significant after a Bonferroni correction for the five tests);
each model vs. spectral statistics p < 10⁻⁴⁸. Every selected model converged.

![Test accuracy per class](results/figures/per_class_accuracy.png)

1. Frozen Clay embeddings transfer to Sentinel-2 land cover: 97.8% test
   accuracy, 10 points above the spectral baseline, although Clay never saw
   EuroSAT and received no date or location.
2. Clay beats SatMAE by 3.4 points, and in every class; the largest gaps are
   Highway (0.946 vs. 0.861), herbaceous vegetation (0.967 vs. 0.921) and
   river (0.977 vs. 0.934). The gap holds for both pooling choices, so it is
   not about which token is used. A plausible reason, not tested here: Clay's
   training also matches DINOv2 features, which tends to give embeddings that
   work with a linear classifier, while SatMAE is a plain masked autoencoder
   usually fine-tuned before use.
3. Joining the two adds 0.2 points, which is not significant: at this level
   SatMAE adds little that Clay does not already have.
4. The band-order error is silent. With the published order SatMAE is not
   worse (0.7 points higher, not significant after correction), so accuracy
   cannot reveal this kind of preprocessing error; checking the data can.

Confusion matrices: [`results/figures/confusion_matrices.png`](results/figures/confusion_matrices.png).

### 6.3 Fewer labels (Q3)

Test accuracy in %, mean ± standard deviation over 10 draws
(`results/label_efficiency.md`, `results/label_efficiency.json`). The last
columns give Clay minus SatMAE in percentage points (mean [lowest, highest
draw]) and how many draws Clay won.

| Training labels | Clay | SatMAE | Spectral statistics | Clay − SatMAE | Clay ahead |
|---|---|---|---|---|---|
| 1% (162 images) | 90.3 ± 1.0 | 76.5 ± 1.6 | 75.6 ± 1.7 | +13.8 [+11.6, +16.3] | 10 of 10 |
| 2% (324) | 92.9 ± 0.5 | 81.8 ± 1.1 | 80.2 ± 1.7 | +11.1 [+10.3, +13.9] | 10 of 10 |
| 5% (810) | 94.8 ± 0.3 | 87.0 ± 0.5 | 84.3 ± 0.7 | +7.8 [+6.9, +8.8] | 10 of 10 |
| 10% (1,620) | 95.7 ± 0.2 | 89.7 ± 0.5 | 86.1 ± 0.2 | +6.1 [+5.4, +7.0] | 10 of 10 |
| 25% (4,050) | 96.9 ± 0.2 | 92.3 ± 0.3 | 87.0 ± 0.2 | +4.6 [+4.1, +5.1] | 10 of 10 |
| 50% (8,100) | 97.4 ± 0.1 | 93.6 ± 0.2 | 87.4 ± 0.1 | +3.7 [+3.2, +4.1] | 10 of 10 |
| 100% (16,200) | 97.8 | 94.7 | 87.6 | +3.0 | (one run) |

At every fraction below 100%, Clay won all 10 draws (exact sign test,
p = 0.002).

![Accuracy against the number of labels](results/figures/label_efficiency.png)

5. Clay's lead grows as labels shrink: +3.0 points with all 16,200 labels,
   +6.1 with 10% and +13.8 with 1%.
6. Clay needs a tenth of the labels or fewer for the same accuracy. With 1%
   (162 images) it reaches 90.3%, as SatMAE does with 10% (89.7%). With 5%
   it matches SatMAE with all the labels (94.8% vs. 94.7%).
7. SatMAE's advantage over the simple spectral statistics needs labels. With
   162 or 324 labels the two are not significantly different (+0.9 and
   +1.5 points; sign test p = 0.34 and 0.11). Clay is 9.7–14.6 points above
   the spectral statistics at every fraction.
8. With few labels, choosing C is itself uncertain: with 1% of the labels,
   SatMAE's chosen C ranged from 0.01 to 10 across the draws. This is part of
   the real cost of having few labels, and the reported spread includes it.

### 6.4 Location (Q4)

Test split, 5,400 images (`results/location.md`, `results/location.json`):

| Clay's location input | Best C | Test accuracy [95% CI] | Macro-F1 |
|---|---|---|---|
| zeros (as in Q1–Q3) | 0.01 | 0.9776 [0.9737, 0.9817] | 0.9765 |
| real | 0.1 | 0.9787 [0.9748, 0.9826] | 0.9777 |
| shuffled (control) | 0.1 | 0.9781 [0.9741, 0.9820] | 0.9772 |
| no image: class of the nearest training image on the map | – | 0.7654 [0.7541, 0.7765] | – |

Paired McNemar tests: real vs. zeros 24 vs. 18 images (p = 0.44); shuffled vs.
zeros 22 vs. 19 (p = 0.76); real vs. shuffled 14 vs. 11 (p = 0.69); all
p = 1.0 after the correction for three tests. With the real location, no
class gains or loses more than three tiles (highway, 0.6 points). The
location input does reach Clay's features: the same image's features with
zeros and with its real location have a mean cosine similarity of 0.990
(lowest 0.930), and with real and shuffled locations 0.998.

The 27,000 images lie in 10 UTM zones, from 28° to 65° N and from 21° W to
34° E (`results/locations.json`). The shuffled control moved a typical image
1,097 km. For the test images, the nearest training image is 1.19 km away at
the median; 47% have one within 1 km and 91% within 5 km. The tallest bar of
the histogram below (0.62–0.72 km) contains the width of one EuroSAT image
(64 px × 10 m = 0.64 km), and the second tallest (0.84–0.97 km) contains its
diagonal (0.91 km): for many test images, the nearest training image is an
adjacent tile.

![Where the images were taken](results/figures/eurosat_locations.png)

![Distance from each test image to the nearest training image](results/figures/nearest_training_distance.png)

9. Clay hardly uses its location input for this task. The input shifts the
   features slightly, but the real location changes accuracy by only +0.1
   point, and the correct location does no better than a wrong one; neither
   difference is significant. So the zeros in Q1–Q3 did not handicap Clay in
   the comparison with SatMAE (which has no location input).
10. EuroSAT's random split leaks location. With no image at all, the class of
    the nearest training image on the map is right 76.5% of the time (the
    majority class: 10.3%), because neighboring tiles, often adjacent ones,
    end up on both sides of the split. Accuracies on this split, for any
    model, likely overstate how well it would do in a new region; this is not
    tested here (Section 8.4). Clay did not exploit this shortcut
    (observation 9).

### 6.5 Run record and reproducibility

**Jobs 1–4.** Clay setup jobs 7245710 and 7245711 ran first, because
`run_all.sh` found no Clay setup in this work folder; they log into the
inference recipe's folder on the cluster and are not committed. GPU for job 3:
Tesla V100-PCIE-16GB. Clay took 99 s for 27,000 images (2.97 GB peak GPU
memory), SatMAE 723 s and 822 s for the two band orders; job 3 took 30 min
33 s in total. Job 4 first fitted the probes one after another on 8 CPUs and
was cancelled after 24 minutes with 3 of 8 feature sets done (log kept,
`poc-linear-probe-7245718`). With the fits in parallel on 24 CPUs it took
1 min 53 s. Clay's result was identical in both runs; the spectral baseline
differed by 5 test images (0.8772 vs. 0.8763).

**Jobs 5–6.** Job 5 (7575145, NVIDIA L40S) read the 27,000 locations and ran
Clay twice, in 49 s and 21 s (2.97 GB peak GPU memory, 16.9 GiB peak RAM);
15 min 55 s in total. Job 6 (7575146) ran the 183 label-efficiency probes of
4 fits each in 119 s and the location probes in 8 s on 24 CPUs; 3 min 14 s in
total. Both error logs are empty.

**Reproducing job 4.** At 100% of the labels the follow-up scripts rerun job
4's probe on the same features. Clay matched to the image in both scripts
(0.97759). SatMAE did not: job 6 chose C = 1 instead of C = 10 and scored
94.74% instead of 94.39%. In job 4 these two values of C were only 3
validation images apart (0.9519 vs. 0.9524). The spectral statistics kept
C = 10 and differed by 2 test images. Job 6 ran on a different compute node
from job 4, and the run record above already showed the same kind of drift
between two runs, so the most likely cause is floating-point differences.
In every rerun so far, only the weakly regularized fits (C = 10) have
drifted; Clay's strongly regularized probe (C = 0.01) has always matched.
Clay's lead with all labels is therefore 3.0–3.4 points depending on the run.
No conclusion changes.

## 7. Status and limitations

**Status.** All six jobs ran on PACE ICE from the committed code, and their
results and logs are committed. Verified along the way: the band layout
(measured from the data), the SatMAE weight load (only the zero-initialized
tensor missing), the Clay loader (it reproduced Clay's published embeddings
in the inference recipe), and the follow-up scripts (they reproduce job 4 for
Clay exactly). Not covered: fine-tuning, a split that keeps regions apart, and
Clay's time input (Section 8.4).

**Limitations.**

- EuroSAT is Sentinel-2 Level-1C (top of atmosphere); Clay's normalization
  statistics are for Level-2A. This follows Clay's own EuroSAT code.
- EuroSAT has no dates, so Clay's time input is always zero, including
  when it receives the real location (Section 2).
- SatMAE sees images resized from 64 to 109 px and center-cropped to 96 px
  (its evaluation transform); Clay sees them at 64 px.
- Frozen features and a linear probe only. Fine-tuning could narrow the gap.
- One split: the standard one, which assigns tiles at random, so
  neighboring tiles fall on both sides (Section 6.4). Every accuracy here,
  for both models, is on this split and describes performance in regions
  represented in training. TorchGeo also distributes a longitude-based split
  of EuroSAT (`EuroSATSpatial`), which was not used here (Section 8.4).
- The probes with C = 10 reproduce only to a few tenths of a point across
  compute nodes (Section 6.5).
- With few labels, C is chosen on few validation images (54 at 1%).
- The explanations offered in observation 2 and in Section 6.5 are
  hypotheses; the experiment measures the differences, not their causes.

## 8. For future contributors

### 8.1 How the pieces connect

All scripts exchange data through two folders on scratch, so a new model or
analysis only has to follow these formats:

- `$CLAY_WORKDIR/satmae-landcover/data/packed/` (job 1, plus job 5):
  `pixels.npy` (uint16 [27000, 13, 64, 64], file band order), `labels.npy`,
  `split.npy` (0 train, 1 validation, 2 test), `names.txt` (the row order),
  `meta.json` (classes, band layout, band indices), `spectral_stats.npy`, and
  `locations.npz` (longitude/latitude of every image, from job 5).
- `$CLAY_WORKDIR/satmae-landcover/embeddings/<name>.npz`: arrays `cls` and
  `mean`, float32 [27000, D], rows in the order of `names.txt`. The probe
  scripts read only these.

### 8.2 Adding a model

1. Write `scripts/embed_<model>.py`. It reads `pixels.npy`, selects bands with
   the indices in `meta.json` (check the band order; Section 6.1 shows why),
   and writes `<name>.npz` with `cls` and `mean`.
2. Run it from job 3 or from a new GPU job, and add the feature set to
   `feature_sets()` in `linear_probe.py` and to `SETS` in
   `label_efficiency.py`.
3. Submit the jobs. The probe code is unchanged, so the new results compare
   directly with the ones above.

### 8.3 Pitfalls already handled here

- **Band order.** TorchGeo's EuroSAT stores B8A last; SatMAE's code assumes
  it ninth. `prepare_eurosat.py` measures the layout from the data.
- **Clay's location and time.** Clay's data preparation orders the location
  longitude first and assumes noon; Clay's example notebooks use latitude
  first, which gave a cosine similarity of 0.968 instead of 1.0 against
  Clay's published embeddings (inference recipe, job 6189009). Use
  `encode_latlon()` from the recipe, as `embed_clay.py` does.
- **SatMAE's environment.** timm 0.3.2 needs a one-line patch for
  torch ≥ 1.9 (job 2 applies it).
- **`__pycache__`.** `config.sh` sets `PYTHONDONTWRITEBYTECODE=1`, because
  the repository does not ignore Python caches and the logs would otherwise
  count them as uncommitted changes.

### 8.4 Directions for continued research

The study is complete within the limits listed in Section 7. Each direction
below follows from one of those limits, and the pipeline already provides
its starting point.

1. **Regions absent from training.** TorchGeo's longitude-based split
   (`eurosat-spatial-{train,val,test}.txt`, available at the dataset
   revision pinned here, with the same split sizes) keeps training and test
   regions apart. The saved features can be reused: the packed arrays follow
   the standard split, but `names.txt` identifies every row, so a `split.npy`
   built from the spatial files is all the probe scripts need. Repeating Q1
   and Q3 on it would show whether Clay's lead, and its label efficiency,
   hold in regions the classifier never saw.
2. **Fine-tuning.** Whether SatMAE, which is usually fine-tuned before use,
   closes the gap when both models are trained end to end. The packed data
   and the splits can be reused; training code is not part of this folder.
3. **Band ablations.** Why SatMAE's wrong band order costs nothing. Removing
   or swapping single bands through the band mapping in `embed_satmae.py`
   would show which bands the model relies on. DevP1130's research pull
   request (#56) measures SatMAE's sensitivity to masked or noisy band groups
   on fMoW-Sentinel and is a natural reference.
4. **A band-order check for Sentinel-2 recipes.** The audit in
   `prepare_eurosat.py` (position of the near-zero cirrus band, correlation
   of B8A with B08) applies to 13-band Sentinel-2 Level-1C files and could
   become a shared check in the Foundry.
5. **Clay's time input.** EuroSAT has no dates; a land-cover dataset with
   acquisition dates would test this input with controls like the ones used
   here for location.

## 9. Credits and references

- SatMAE environment versions and the timm 0.3.2 patch follow DevP1130's
  SatMAE recipe (pull request #28). acceleratorxm7 reproduced the Clay
  inference recipe this work builds on (pull request #36).
- EuroSAT: P. Helber, B. Bischke, A. Dengel, D. Borth, "EuroSAT: A Novel
  Dataset and Deep Learning Benchmark for Land Use and Land Cover
  Classification," IEEE JSTARS, 2019. Copy and split files from TorchGeo.
- SatMAE: Y. Cong et al., "SatMAE: Pre-training Transformers for Temporal and
  Multi-Spectral Satellite Imagery," NeurIPS 2022;
  https://github.com/sustainlab-group/SatMAE.
- Clay v1.5: Clay Foundation, release notes and code,
  https://github.com/Clay-foundation/model (commit `f14e698`); location and
  time encoding from https://github.com/Clay-foundation/stacchip
  (`prechip.py`).
- Standard EuroSAT split: M. Neumann, A. S. Pinto, X. Zhai, N. Houlsby,
  "In-domain representation learning for remote sensing," arXiv:1911.06721,
  2019. Spatial split (`EuroSATSpatial`) and the dataset copy: A. J. Stewart
  et al., "TorchGeo: Deep Learning With Geospatial Data," ACM SIGSPATIAL 2022.
- Linear probes with a fraction of the labels: Y. Wang et al., "SSL4EO-S12:
  A Large-Scale Multi-Modal, Multi-Temporal Dataset for Self-Supervised
  Learning in Earth Observation," arXiv:2211.07044, 2022.
