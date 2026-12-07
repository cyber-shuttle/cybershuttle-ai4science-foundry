# CEBRA Achilles

I trained CEBRA-Behavior from scratch on `rat-hippocampus-single-achilles` and decoded position from the 3D embedding. No pretrained weights. The run is ICE job 6166173, one L40S, seed 0.

## Sources

CEBRA 0.6.1: https://github.com/AdaptiveMotorControlLab/CEBRA

Paper: https://doi.org/10.1038/s41586-023-06031-6

Training settings: https://cebra.ai/docs/demo_notebooks/Demo_hippocampus.html

Decoder, 36 neighbors, cosine: https://cebra.ai/docs/demo_notebooks/Demo_decoding.html

Figure 2d: https://cebra.ai/docs/cebra-figures/figures/Figure2.html

Data is `cebra.datasets.init("rat-hippocampus-single-achilles")`: http://dx.doi.org/10.6080/K0862DC5

The loader downloads `achilles.jl.gz`, checks the MD5, and writes `data/rat_hippocampus/achilles.jl`. The scripts set `CEBRA_DATADIR` to `data/` before importing cebra. Parameters are in `config.yaml`.

## Setup

Do these in order. Step 1 runs on your machine. Step 2 and 3 run on ICE. The recipe is on the `cebra-model` branch of the fork, not on `main`.

### 1. Clone the fork and check out the branch

```bash
git clone https://github.com/kr45732/cybershuttle-ai4science-foundry.git
cd cybershuttle-ai4science-foundry
git checkout cebra-model
```

### 2. Copy the recipe to ICE and install dependencies

```bash
rsync -av registry/models/biology/cebra/ GT_USERNAME@login-ice.pace.gatech.edu:scratch/cebra-achilles/
ssh GT_USERNAME@login-ice.pace.gatech.edu
module load python/3.12.5
cd ~/scratch/cebra-achilles
python3 -m venv ../cebra-venv
source ../cebra-venv/bin/activate
python -m pip install -r requirements.txt
```

`../cebra-venv` is `~/scratch/cebra-venv` when the recipe is at `~/scratch/cebra-achilles`. `scripts/ice_job.sbatch` uses that same relative location, based on the directory you submit from. If your scratch directory is not `~/scratch`, rsync the recipe into your scratch path, `cd` into that copy, and still create `cebra-venv` in its parent directory. To use an environment somewhere else: `sbatch --export=ALL,CEBRA_VENV=/path/to/venv scripts/ice_job.sbatch`

## Run

### 3. Run inference

```bash
sbatch scripts/ice_job.sbatch
squeue -u "$USER"
```

The job requests account `coc`, qos `coc-ice`, partition `ice-gpu`, one L40S, 8 cpus, 32G, and 2 hours. It runs `scripts/smoke_test.py` for 5 iterations, then `scripts/run_hippocampus.py` for 5000 iterations and a second fit with the training labels shuffled. Output goes in `results/`.

## Results

`logs/cebra-achilles-6166173.out` has `SMOKE PASS` and `RUN PASS` on an L40S, cuda True. Scores are in `results/metrics.json`.

- behavior: R² 0.801, median error 7.63 cm, fit 28 s
- shuffled labels: R² -0.021, median error 47.7 cm, fit 25 s
- Figure 2d: about 0.734 and 5.8 cm, shuffled about -0.499 and 44.7 cm

The behavior embedding tracks position. The shuffled one does not, so the decoder is using the labels. Figure 2d is a median of 10 runs and 3 splits, and this is one seed, so the R² values land further from the paper than the errors do. Embeddings are the `.npy` files. Predictions are the `.npz` files.

## Problems

A V100 job, 6166048, failed the smoke test with `no kernel image is available for execution on the device`. This torch build has no V100 kernel. The error is in `logs/cebra-achilles-6166048.err`. The sbatch file asks for an L40S.

If the Achilles dataset is `not found in options`, pandas is missing. CEBRA imports Allen before hippocampus, and Allen needs pandas.

If the job prints `CEBRA virtual environment was not found`, the activate script was not at `../cebra-venv`, or not at the path in `CEBRA_VENV`. Create the environment on the login node before `sbatch`.

## Robustness

I wanted to see if position decoding still works when the test neurons are noisy, or when some of them are missing. ICE job 7231320, one H200, seed 0. Same 80/20 split as the original run. `scripts/robustness.py` trains one model on the clean training data and fits the 36-neighbor kNN on those embeddings. After that, the test neural input is the only thing that changes.

Noise is Gaussian, 0.25x and 0.5x each training neuron's standard deviation. For missing neurons I set 25% or 50% of the test columns to 0 for the whole test window. Seed 0 picks which columns.

Scores are in `results/robustness/metrics.json`. The plot is `results/robustness/median_error.png`.

- clean test: R² 0.803, median error 7.69 cm
- noise 0.25: R² 0.762, 7.97 cm
- noise 0.5: R² 0.711, 9.57 cm
- 25% zeroed: R² 0.717, 8.71 cm
- 50% zeroed: R² 0.726, 10.60 cm

The error goes up as the test input gets worse. At 50% zeroed the R² is a bit higher than at 25%, but the median error is worse, 10.6 cm vs 8.7 cm.

## Cleanup

```bash
scancel JOBID
rm -rf "$HOME/scratch/cebra-venv" "$HOME/scratch/cebra-achilles"
```

## Paired neuron dropout

In the first run, I picked the neurons for 25% and 50% dropout separately. For the follow-up, I wanted to see what happens when I drop 30 more neurons from the same starting set. I trained CEBRA and fit the 36-neighbor decoder once on the clean training data. For each of ten seeds, I shuffled the 120 neurons, zeroed the first 30 for the 25% test, then zeroed the first 60 for the 50% test. I used the same selected neurons across all test bins within each condition.

After setting up the dataset and ICE environment as described above, submit from the CEBRA recipe directory:

```bash
mkdir -p logs
sbatch --gres=gpu:l40s:1 --cpus-per-task=2 scripts/paired_dropout_job.sbatch
```

Use `config.paired_dropout.yaml` to reproduce the fit and dropout seeds. The job writes `results/assignment6-<job ID>/metrics.json` with the baseline, each mask and its scores, and the paired differences.

ICE job 7620514 completed in 4 minutes 2 seconds on one L40S. See the [per-seed metrics](results/assignment6-7620514/metrics.json) and [execution log](logs/cebra-assignment6-7620514.out).

| Condition | Median absolute position error (cm) | Position R² |
| --- | ---: | ---: |
| Clean baseline | 7.29 | 0.818 |
| 25% dropout, mean ± sample SD | 8.94 ± 1.03 | 0.719 ± 0.071 |
| 50% dropout, mean ± sample SD | 13.72 ± 1.87 | 0.449 ± 0.164 |
| Paired difference (50% minus 25%), mean ± sample SD | +4.78 ± 1.49 | −0.270 ± 0.156 |

Median absolute error increased in all ten pairs. Position R² fell in nine pairs. The ten masks characterize channel-selection variability on one recording, one temporal split, and one fitted model. Testing across animals or sessions would require additional recordings.
