# FourCastNet research: why my 192 h Z500 ACC is below the paper's

This folder holds the research I did on top of my FourCastNet inference recipe (PR #48, `registry/models/climate/fourcastnet/ice-v100-rollout`). That recipe rolls the AFNO backbone forward 234 hours from the first state of the 2018 ERA5 file and scores it against ERA5. Its Z500 anomaly correlation (ACC) is 0.995 at 24 hours and first falls below 0.6 at 174 hours. At 192 hours it is 0.443, while the paper's control curve (Figure 7(a) of Pathak et al., 2022) is near 0.71 by my reading of the figure. My validation notes listed three possible causes: the initial condition is an unusually hard case, my checkpoint and statistics files do not match the ones behind the paper's curve, or ACC is computed differently. This research tests those causes with the one dataset the demo bundle provides. This pull request is separate from the inference recipe and does not change it.

**Current status.** Assignment 5 (seeded initial-condition ensembles, Slurm job 7247582) and Assignment 6 (four checks, E1 to E4, jobs 7655329 and 7656152) have run on PACE-ICE on Tesla V100 nodes, and their outputs are in this folder. None of the explanations I tested accounts for the gap. Noise in the initial state does not reach the paper's value. The best of the 8 starts that can reach 192 hours scores 0.648. No ACC definition scores higher than the upstream one. The one statistics mismatch I found, in channel 15, cannot be removed without destroying the forecast. The gap is still unexplained. The main thing I could not test is averaging over many dates and seasons, which needs more ERA5 data than the demo bundle holds (section 7).

## 1. Where to look (for reviewers)

| What | Path |
|---|---|
| Ensemble runner (imports NVlabs `inference/inference.py` unchanged, seeded members, online statistics) | `scripts/ensemble_inference.py` |
| Ensemble and ACC statistics in numpy (latitude weighting copied from upstream) | `scripts/ens_stats.py` |
| Assignment 6 runner (unperturbed rollout from every usable start in the file) | `scripts/multi_ic_inference.py` |
| Assignment 6 helper functions (ACC definitions, persistence, statistics check) | `scripts/a6_stats.py` |
| Assignment 6 analysis (E1 to E3 tables and figures) | `scripts/a6_diagnostics.py` |
| Assignment 6 channel 15 re-normalization test (E4) | `scripts/a6_shift_test.py` |
| Assignment 5 analysis (control check, figures, tables) | `scripts/analyze_ensemble.py` |
| Config patcher copied from PR #48 | `scripts/configure_paths.py` |
| Slurm jobs | `slurm/run_ensemble.sbatch` (5-task array), `slurm/run_a6.sbatch`, `slurm/run_a6_shift.sbatch` |
| Tests (no GPU needed) | `tests/` |
| Assignment 5 results: tables, figures, per-member arrays | `outputs/` (start with `outputs/ensemble_summary.md`) |
| Assignment 6 results: tables, figures, per-start arrays | `outputs_a6/` (start with `outputs_a6/a6_summary.md`, then `outputs_a6/a6_shift_summary.md` for E4) |
| Slurm logs and GPU memory samples from real jobs, including the failed first array | `logs/` |
| Reference curves | `reference/z500_skill_6205007.csv` (control from PR #48), `reference/paper_z500_acc_approx.csv` (paper values read by eye) |

## 2. Research questions

Assignment 5 asked two things. First, does the spread of single-member Z500 ACC at 192 hours, across 20-member ensembles of seeded Gaussian noise at four amplitudes (0.01, 0.05, 0.1 and 0.3 standard deviations of each channel), include the paper's value? Second, is the ensemble spread comparable to the error of the ensemble mean? Upstream `gaussian_perturb` adds `level * randn` to the z-score normalized initial state of all 20 channels, so the noise is spatially white and not flow-dependent. Upstream draws it without a seed, so my runner seeds the generator with `seed0 + member_index` before each member. With level 0 it reproduces the unmodified rollout of job 6205007.

Assignment 6 asked what else could explain the gap, using the same bundle. E1 runs the unperturbed model from every usable start in the file and compares the ACC spread with the paper and with a persistence forecast. E2 scores the start-0 forecast with four ACC definitions, to see how much the choice of climatology and weighting moves the number. E3 compares each channel's window mean and standard deviation with the released `global_means.npy` and `global_stds.npy`, to catch a mismatched statistics file. E3 flagged one channel, so E4 re-normalizes that channel with a different mean, reruns the start-0 forecast, and shows how much the Z500 and T850 ACC depend on it.

## 3. Dependencies and environment

The environment is the one from PR #48: Python 3.10, torch 2.2.2+cu121 and numpy 1.26.4, in the conda environment `fourcastnet-inference` built from `../ice-v100-rollout/environment/environment.yml`. The experiments add no dependency beyond matplotlib, which the recipe already uses, and h5py, which upstream already needs. The NVlabs clone must be at commit `93360c1720a9f97aabf970689f21c9fad8737788`, and the Slurm jobs stop at the start if it is not. Jobs ran on PACE-ICE (partition `ice-gpu`, account `coc`) with 1 V100, 8 CPU cores and 64 GB of RAM. The GPU type is pinned with `--gres=gpu:v100:1` because an unpinned request put four tasks on AMD MI210 nodes, where this PyTorch build cannot run (section 6). The environment file and the download script live in PR #48 and this README refers to them by relative path under `../ice-v100-rollout/`, which resolves once that PR is merged.

## 4. Data and weights

Nothing new needs downloading. The 2018 ERA5 file, `backbone.ckpt` and the statistics files come from the NVIDIA demo bundle, which `../ice-v100-rollout/scripts/download_artifacts.sh` fetches over HTTPS, extracts and checks against `docs/CHECKSUMS.sha256` in that folder. The bundle is about 4 GB. Put it on scratch, not in the 30 GB home quota:

```bash
../ice-v100-rollout/scripts/download_artifacts.sh ~/scratch/fcn-artifacts
```

The evaluation file holds 40 consecutive 6-hour states, from 2018-01-01 00:00 UTC to lead 234 hours. That is the limit on everything in this folder.

## 5. How to run

Connect to the GT VPN, `ssh <gt-username>@login-ice.pace.gatech.edu`, build the recipe's environment and artifacts as described in the recipe's README, then:

```bash
git clone -b <branch> https://github.com/<fork>/cybershuttle-ai4science-foundry.git ~/scratch/foundry
cd ~/scratch/foundry/registry/models/climate/fourcastnet/ic-ensemble-research
module purge; module load miniforge; module load miniforge; module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fourcastnet-inference

# patch config/AFNO.yaml once; array tasks would otherwise race to rewrite it
python scripts/configure_paths.py --fourcastnet-repo ~/FourCastNet --artifact-root ~/scratch/fcn-artifacts

# find your account with: sacctmgr show associations user=$USER format=account,qos,partition
sbatch --account=<acct> slurm/run_ensemble.sbatch     # Assignment 5, about 10 minutes per task
sbatch --account=<acct> slurm/run_a6.sbatch           # Assignment 6 E1 to E3, about 12 minutes
sbatch --account=<acct> slurm/run_a6_shift.sbatch     # Assignment 6 E4, needs the run_a6 output directory (MULTI_IC_DIR), about 5 minutes
python scripts/analyze_ensemble.py --results-dir outputs
```

`run_a6.sbatch` runs `scripts/a6_diagnostics.py` itself and copies the summary, figures and per-start arrays into `outputs_a6/`. The 660 MB fields file stays on scratch. Submit from this folder, because the job scripts build their paths from the submit directory. The tests need only numpy, matplotlib and h5py and take seconds: `python tests/test_ens_stats.py`, `python tests/test_pipeline_mock.py` and `python tests/test_a6.py`. They use a fake model and check code paths and arithmetic, so they say nothing about FourCastNet.

## 6. Results

All numbers are from one initial date, 2018-01-01 00:00 UTC, or from starts inside the same 234-hour window. The paper values are approximate, read by eye from Figure 7(a), and are listed in `reference/paper_z500_acc_approx.csv`.

### 6.1 Control and cross-checks

The unperturbed control in job 7247582 reproduces job 6205007 over all 40 steps, with a maximum ACC difference of 4.96e-07 and a maximum RMSE difference of 4.88e-07. My numpy statistics match upstream's torch functions to 1.02e-04 for Z500 RMSE and 9.12e-08 for Z500 ACC, and to 5.58e-07 and 9.95e-08 for T850. The same ACC recomputation in `a6_diagnostics.py` agrees with the value `inference.py` wrote to 9.12e-08 for Z500 and 9.95e-08 for T850. The E4 control (f = 0) reproduces start 0 of the multi-start run exactly.

### 6.2 Initial-condition ensembles (Assignment 5)

Each row is 20 members at one noise level, from the same start. Spread/RMSE is the adjusted ratio (spread scaled by the square root of 1 + 1/N, divided by the RMSE of the ensemble mean). The control member scores 0.443 at 192 hours, and the paper's approximate 0.71 lies outside every range.

| noise (std of each channel) | Z500 ACC at 192 h, member range | Z500 spread/RMSE at 192 h | Z500 spread/RMSE at 234 h |
|---|---|---|---|
| 0.01 | 0.434 to 0.454 | 0.06 | 0.10 |
| 0.05 | 0.417 to 0.486 | 0.22 | 0.31 |
| 0.1 | 0.372 to 0.526 | 0.37 | 0.47 |
| 0.3 | 0.229 to 0.589 | 0.70 | 0.98 |

The Z500 ensembles are underdispersive at every noise level, with the ratio approaching 1 only at noise 0.3 and 234 hours. T850 at noise 0.3 is overdispersive at long leads (ratio 1.56 at 168 hours and 2.71 at 234 hours), and the member fields were not saved, so I could not look into why. A member takes about 21 seconds on a V100 and the job peaked at 10,470 MiB of GPU memory, against 10,390 MiB for the control.

### 6.3 E1: start-time sensitivity (Assignment 6)

The model ran unperturbed from every start in the file that leaves at least 6 states to score (35 starts, 6 hours apart). N is the number of starts that reach the lead. The starts overlap heavily, so they are not independent samples. Persistence means are averaged over a different set of starts at each lead, so they do not fall steadily with lead time.

| Z500 lead (h) | N | min | mean | max | start 0 | paper (approx) | persistence mean |
|---|---|---|---|---|---|---|---|
| 96 | 24 | 0.871 | 0.897 | 0.914 | 0.878 | 0.93 | 0.324 |
| 144 | 16 | 0.697 | 0.751 | 0.803 | 0.739 | 0.83 | 0.275 |
| 192 | 8 | 0.362 | 0.540 | 0.648 | 0.443 | 0.71 | 0.356 |
| 234 | 1 | 0.287 | 0.287 | 0.287 | 0.287 | 0.61 | 0.175 |

| T850 lead (h) | N | min | mean | max | start 0 | persistence mean |
|---|---|---|---|---|---|---|
| 96 | 24 | 0.814 | 0.840 | 0.882 | 0.831 | 0.313 |
| 144 | 16 | 0.663 | 0.696 | 0.735 | 0.692 | 0.314 |
| 192 | 8 | 0.322 | 0.478 | 0.574 | 0.402 | 0.259 |
| 234 | 1 | 0.234 | 0.234 | 0.234 | 0.234 | 0.214 |

Averaging over starts raises Z500 ACC at 192 hours from 0.443 to 0.540, and the best single start reaches 0.648. Every start, including the best, stays below the paper's approximate value at 96, 144 and 192 hours. The start does matter a lot at 192 hours, where the range across starts is 0.286, but it leaves a gap of at least 0.06 to the paper's value.

### 6.4 E2: four ACC definitions on the start-0 forecast

Upstream ACC uses the annual `time_means.npy` climatology, latitude weights and no centering. The other columns remove the weights, subtract each field's spatial mean, or replace the climatology with the mean of the 40-state window.

| var | lead (h) | upstream | unweighted | centered | window-mean clim | persistence |
|---|---|---|---|---|---|---|
| z500 | 96 | 0.878 | 0.866 | 0.878 | 0.748 | 0.282 |
| z500 | 144 | 0.739 | 0.717 | 0.738 | 0.529 | 0.262 |
| z500 | 192 | 0.443 | 0.359 | 0.441 | 0.201 | 0.335 |
| z500 | 234 | 0.287 | 0.284 | 0.285 | 0.186 | 0.175 |
| t850 | 96 | 0.831 | 0.851 | 0.830 | 0.710 | 0.241 |
| t850 | 144 | 0.692 | 0.670 | 0.689 | 0.465 | 0.342 |
| t850 | 192 | 0.402 | 0.322 | 0.396 | 0.135 | 0.231 |
| t850 | 234 | 0.234 | 0.204 | 0.230 | 0.140 | 0.214 |

For Z500 the upstream definition gives the highest ACC at every lead (tied with the centered one at 96 hours), so the choice of definition moves the score down and cannot account for a paper value of 0.71.

### 6.5 E3: window statistics against the released statistics

For each of the 20 channels I compared the window mean and standard deviation with `global_means.npy` and `global_stds.npy`, with z = (window mean minus global mean) over the global std. Nineteen channels have |z| below 0.5 and a standard deviation ratio between 0.67 and 1.02. Z500 (channel 14) has z = 0.40 and T850 (channel 5) has z = 0.41. Channel 15, which is t500 in the paper's channel order, is flagged: the window mean is 258.4 and the released global mean is 202.9, with z = 4.81 and a standard deviation ratio of 0.93. The spatial mean of channel 15 in `time_means.npy` is 202.87, so the two released statistics files agree with each other and disagree with the bundled data. Channel names follow the paper's table order, and only indices 5 and 14 are confirmed by upstream's code.

The upstream ACC is uncentered, so this offset of 4.8 standard deviations dominates the anomalies of that channel and the t500 ACC from the same forecasts is 0.997 to 0.999 at every lead. I read that number as a symptom of the offset and not as forecast skill.

### 6.6 E4: re-normalizing channel 15

I moved the mean used to normalize channel 15 a fraction f of the way from the released value to the window's value, and reran the start-0 forecast. At f = 1 the channel enters the model at 0 standard deviations in place of +4.81. The f = 0 row is the unchanged control. Nothing was retrained.

| f | channel 15 input (std) | Z500 ACC 96 h | Z500 ACC 192 h | T850 ACC 96 h | T850 ACC 192 h |
|---|---|---|---|---|---|
| -0.5 | +7.22 | 0.037 | 0.020 | 0.025 | 0.014 |
| 0 (control) | +4.81 | 0.878 | 0.443 | 0.831 | 0.402 |
| +0.5 | +2.41 | 0.034 | -0.008 | 0.077 | 0.076 |
| +1.0 | 0.00 | -0.091 | -0.009 | 0.072 | 0.076 |
| +1.5 | -2.41 | -0.080 | -0.009 | 0.072 | 0.076 |

Every shift I tried, including moving halfway, removes the forecast skill. The released weights need channel 15 at +4.81 standard deviations, so the offset belongs to the checkpoint and I cannot treat it as a defect that explains the gap. I did not establish why. A mean of 202.9 is much colder than the 500 hPa temperature, which suggests the released statistics for that channel describe a different quantity than the one the checkpoint sees, but I could not check that with the files in the bundle. The full table with all four leads is in `outputs_a6/a6_shift_summary.md`.

### 6.7 What the results say about the three candidate causes

The first candidate was an unusually hard initial condition. Start choice moves 192 hour ACC between 0.362 and 0.648, which is a large effect, and it explains part of the gap to 0.71 without reaching it. The second candidate was a mismatch between my files and the paper's. I found no evidence that a mismatch hurts the forecast, and E3 cannot show that the released statistics equal the ones used in training. The third candidate was a difference in how ACC is computed. None of the four definitions scores higher than the upstream one. The gap at 192 hours is therefore partly but not fully explained by the start, and the part that remains is untested here.

### 6.8 Jobs

| Job | What it was | Result |
|---|---|---|
| 7246805 | First ensemble array, no GPU type requested | Tasks 0 to 3 failed with exit 127 after 17 seconds on AMD MI210 nodes (`gres/gpu:mi210`), where this PyTorch build cannot run. Task 4 was cancelled at 6 minutes 55 seconds on a V100. |
| 7247582 | Ensemble array, `--gres=gpu:v100:1` | All 5 tasks completed (3:39, 9:59, 9:56, 9:59 and 9:55 elapsed). |
| 7655329 | Multi-start run and E1 to E3 (V100-PCIE-16GB) | Completed in 11 minutes 55 seconds, 34 GB peak host memory. |
| 7656035 | Diagnostics rerun on `ice-cpu` after a login node killed the process (exit 137) | Completed in 1 minute 27 seconds, 6.8 GB. Its output was superseded by job 7656152. |
| 7656152 | E4 and regenerated E1 to E3 summary (V100) | Completed, with the f = 0 control identical to the multi-start run. |

The logs are in `logs/`.

## 7. Known limitations and what a future contributor could do

There is one initial date (2018-01-01 00:00 UTC) and one 234-hour window, so none of this says anything about FourCastNet's average skill. The 35 starts in Assignment 6 are 6 hours apart and overlap heavily, only 8 of them reach 192 hours, and the paper's curve averages forecasts from many dates, so Assignment 6 does not replace running from other dates. The noise in Assignment 5 is spatially white and not flow-dependent, its amplitude is a free parameter, and I did not verify that the 0.3 level matches the paper's protocol. ERA5 initial states are better than operational analyses, so skill is optimistic. The paper values in `reference/paper_z500_acc_approx.csv` were read by eye from Figure 7(a) and are approximate. Member fields were not saved, so I could not look into why T850 members drift at noise 0.3. The E3 statistics check detects a swapped or mismatched file and cannot show that the released statistics are the ones used to train the checkpoint. E4 changes only the initial state's channel 15, at one start, without retraining, and I did not find out why the released statistics for that channel differ so much from the bundled data.

The most useful next experiments, in order, are these. First, forecasts from many more ERA5 dates, for example by pulling 6-hourly 0.25 degree fields for the 20 channels from the Copernicus CDS or WeatherBench2 and writing them in the same HDF5 layout as the bundle, so the paper's average-over-dates protocol can be compared directly. Second, recomputing ACC with a daily climatology instead of the annual `time_means.npy`. Third, flow-dependent perturbations such as differences between ERA5 states at nearby times, with CRPS as the ensemble score. Fourth, saving a few members' fields to examine the T850 drift. `ensemble_inference.py` and `multi_ic_inference.py` take the initial-state index and noise level as arguments, so the first and third need data preparation and no change to the model code.

## 8. Reference

Pathak, J. et al. (2022). FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators. arXiv:2202.11214. Code: https://github.com/NVlabs/FourCastNet (BSD 3-Clause).
