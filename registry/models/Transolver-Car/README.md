# Transolver × DeepONet: Accuracy vs. Cost Experiments on ShapeNet-Car

**Status (Dec 8, 2026):** Assignment 5 (7 variants) and Assignment 6 (16 follow-up experiments) both ran to completion with no failed runs.
Results are on one data split (fold 0, 100 test cars) and few seeds. This is exploratory research code, not merge-ready.

## Description
This repository is a research project that combines Transolver and DeepONet.
It asks how much of Transolver's accuracy on ShapeNet-Car (surface pressure, air speed and drag) a much lighter DeepONet can retain,
and what it saves in inference time, memory, and input requirements.

- **Assignment 5** tested a plain DeepONet, DeepONets distilled from Transolver's predictions, and DeepONets whose branch input is a frozen Transolver embedding.
- **Assignment 6** asked why the plain DeepONet is so much worse and tested candidate fixes: an order-invariant (PointNet-style) point-cloud branch with per-step
  resampling, dropout, weight decay, early stopping on held-out training cars, smaller sensor sets, a position-only trunk, and repeated seeds.

Headline result: the order-invariant branch cut pressure error from 0.316 to 0.212 and raised the drag-ranking correlation from 0.31 to 0.89 with 0.87M trainable
parameters (Transolver: 3.86M), but Transolver stays ahead (pressure error 0.0773, Spearman 0.992). Details are in [Validation](#validation).

My work is in `Car-Design-ShapeNetCar/hybrid_deeponet.py`, `Car-Design-ShapeNetCar/scripts/summarize_results.py`, `jobs/`, `logs/`, and this README.
The rest of the code is my slimmed-down copy of [thuml/Transolver](https://github.com/thuml/Transolver) from
[Magical452/Transolver-Car](https://github.com/Magical452/Transolver-Car).

## Requirements
- Cluster: Georgia Tech PACE ICE (AI Makerspace), Red Hat Enterprise Linux 9.8
- GPU: 1x NVIDIA GPU with CUDA. Assignment 5 ran on a Tesla V100 (16 GB); Assignment 6 ran on a Quadro RTX 6000 (24 GB). Partition ice-gpu, account coc, QOS coc-ice.
	- No A100 is needed for the experiments here. Training Transolver itself (`jobs/train*.sbatch`) took 3 hours (100 epochs) and 8 to 9 hours (200 epochs).
- Job resources: 8 CPUs, 32 GB memory
- Module: anaconda3
- Python: 3.8.20
- PyTorch: 2.4.1 (CUDA 12.1 build, installed from pip)
- numpy: 1.24.4 (installed with the constraint <2)
- scipy: 1.10.1 (comes with scikit-learn)
- scikit-learn: 1.3.2
- torch-cluster: 1.6.3 (+pt24cu121, from the PyG wheel index for torch-2.4.0+cu121)
- torch_geometric: 2.6.1
- vtk: 9.5.2
- timm: 1.0.30 (also installs torchvision 0.19.1)
- einops: 0.8.1
- Full pinned list: requirements-frozen.txt
- Disk: about 2 GB for the zip, 5.8 GB unpacked, 14 GB preprocessed

## Installation
### Initializing Model
1. If your computer's IP address is broken (like mine), use a Global Protect VPN from vpn.gatech.edu.
2. Sign in to your login node with `ssh <gt username>@login-ice.pace.gatech.edu`, input your password, and then run `cd scratch`
3. Clone the repo using `git clone https://github.com/Magical452/Transolver_x_DeepONet.git` and then run `cd Transolver_x_DeepONet`
4. Load anaconda and git into your login node with `module load anaconda3` and `module load git2.45.2` respectively
5. Create and activate the environment with these commands:
	- `conda create --prefix $HOME/scratch/envs/transolver python=3.8 -y`
	- `conda activate $HOME/scratch/envs/transolver`
6. Install packages in this order: (Note: the order is important due to torch-cluster needing to match the installed PyTorch and CUDA version)
	- python -m pip install --no-cache-dir torch==2.4.1
	- python -m pip install --no-cache-dir "numpy<2"
	- python -m pip install --no-cache-dir torch-cluster -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
	- python -m pip install --no-cache-dir torch_geometric==2.6.1
	- python -m pip install --no-cache-dir vtk timm einops scikit-learn
7. Create a directory named "data" in the repo root directory, go into that directory, and run
`wget -c  http://www.nobuyuki-umetani.com/publication/mlcfd_data.zip`
8. Run `mkdir -p preprocessed_data`, then `cd preprocessed_data`.
9. Run `cd ..`, then `unzip -q mlcfd_data.zip`, then `cd mlcfd_data`, then `cd training_data`.
10. Run `for f in param*.tar.gz; do tar -xzf "$f"; done` to unzip all the tar.gz files (This will take a few minutes, don't interrupt it.)
11. Check: `ls data/mlcfd_data/training_data` should list `param0` through `param8`.
Note: DO NOT REMOVE OR RENAME these folders. The jobs scripts look for them. `config.sh` holds the default paths (`DATA_DIR`, `SAVE_DIR`, `ENV_DIR`);
override them from the environment if your layout differs.
### Preprocessing (takes about 1.5 hours)
1. Return to the repo root directory
2. Run `mkdir -p logs`
3. Run `sbatch jobs/test.sbatch`
	- It runs `main.py` for 1 epoch with `--preprocessed 0`. The long part is the preprocessing (the 7-value node inputs: position, signed distance and surface normal),
	  which is written to `data/preprocessed_data`. The 1-epoch training that follows is only a smoke test.
### Trained Transolver checkpoints
The experiments need my trained Transolver weights (no pretrained weights were available from the authors):
`metrics/Transolver/0/200_0.5/model_200.pth` (teacher and hybrid encoder, 200 epochs) and `metrics/Transolver/0/100_0.5/model_100.pth` (100-epoch encoder).
These come from `jobs/train200.sbatch` and `jobs/train100.sbatch`. The plain DeepONet runs do not need them.

## Usage
### Checks
1. Confirm the preprocessed data and the two checkpoints above exist.
2. Check `config.sh` paths if your data is not under the repo root.
### Operation
1. Submit from the repo root. The GPU constraint `-C 'cuda12|cuda13'` is already included in both scripts:
	- Assignment 5 (7 runs, about 31 minutes on a V100): `bash jobs/submit_poc.sh`
	- Assignment 6 (16 runs, about 1 hour 3 minutes on a Quadro RTX 6000): `bash jobs/submit_a6.sh` (writes to `Car-Design-ShapeNetCar/results_a6/`)
2. Check the queue with `squeue -u <username>`, and follow the log with `tail -f logs/poc-a6-<jobid>.out` (or `logs/poc-suite-<jobid>.out`).
3. Look for `cuda available: True` near the top of the log. If it says `False`, cancel the job and resubmit; see the Troubleshooting Log.
4. Check that the job finished (`sacct` command) and that the log ends with `SUITE DONE. failed runs: none`.
5. Read the `FINAL {...}` line for each run, or build one table from the saved files, from `Car-Design-ShapeNetCar/`:
   `python scripts/summarize_results.py results_poc results_a6 --out results_summary`
   (writes `results_summary.csv` and `results_summary.md`, including mean ± std for configurations with several seeds).
6. To run a single configuration, call the script directly, for example an order-invariant DeepONet:
   `cd Car-Design-ShapeNetCar && python -u hybrid_deeponet.py --data_dir <DATA_DIR> --save_dir <SAVE_DIR> --model deeponet --branch pointnet --resample --epochs 40 --drag --cpu_time --out_dir results_a6`

Notes:
- Each suite runs its variants in priority order and saves each result as it finishes, so partial results survive a timeout.
- Each DeepONet or hybrid run trains in about 2 minutes. Data loading (about 3 minutes) and Transolver teacher/feature setup (about 50 s per run) take most of the wall time.
- Each run folder holds `metrics.json`, `train_log.json` and `head.pt` (about 15 MB; do not commit these for new runs).

### Variants
Assignment 5 (`--suite`, `results_poc/`):

| Run | Branch input | Training target |
|---|---|---|
| `deeponet` | subsampled, x-sorted surface point cloud (2048 points, 6144-d) | ground truth |
| `deeponet --distill --distill_alpha 0` | same | Transolver predictions |
| `deeponet --distill --distill_alpha 0.5` | same | 0.5 × ground truth + 0.5 × Transolver |
| `transolver` | n/a (evaluates the trained checkpoint, no training) | n/a |
| `hybrid --embed slice` (200-epoch encoder) | frozen Transolver slice tokens (8192-d) | ground truth |
| `hybrid --embed meanmax` (200-epoch encoder) | frozen mean+max pooled features (512-d) | ground truth |
| `hybrid --embed slice` (100-epoch encoder) | frozen slice tokens, earlier checkpoint | ground truth |

Assignment 6 (`--suite --suite_set a6`, `results_a6/`; defined in `SUITE_A6` in `hybrid_deeponet.py`). Each option is off by default, and with default settings the code
reproduces the Assignment 5 results exactly:

| Option | Meaning |
|---|---|
| `--seed N` | random seed (initialisation and sensor sampling) |
| `--n_sensors N` | number of surface points in the branch input (default 2048) |
| `--branch pointnet` | order-invariant branch: shared per-point MLP, then max and mean pooling (`PointNetBranch`) instead of the flattened x-sorted input |
| `--resample` | draw a fresh random sensor subset at every training step |
| `--trunk_cols pos` | trunk sees only x, y, z (no signed distance or normals) |
| `--weight_decay W` | switches Adam to AdamW with this weight decay |
| `--dropout P` | dropout in the branch and trunk MLPs |
| `--holdout K` | hold out K training cars (fixed split, seed 12345) and restore the epoch with the lowest held-out pressure + speed error; test cars never choose the epoch |

Distillation target: `α · y_true + (1 − α) · y_teacher`, so α = 0 is pure distillation. All DeepONet variants share the
same trunk (Fourier-feature MLP on the 7-d node input of position, SDF and normal, unless `--trunk_cols pos`) and output 3 velocity components plus
pressure. Loss is MSE on velocity plus `reg × MSE` on surface pressure (`reg = 1.0`). All trained runs used 40 epochs,
learning rate 1e-3, batch size 4, 8192 volume query points per car per step, latent 128, hidden 256.

## Validation
All metrics are on the 100 held-out test cars (fold 0), final epoch unless stated. Errors are relative L2 (pressure, velocity) and relative drag-coefficient error.
Spearman ρ compares predicted and true drag across the 100 cars.

### Assignment 5 results (single seed, 1× Tesla V100)

| Model | Pressure err | Speed err | Drag err | Spearman ρ (drag) | GPU ms/car | CPU ms/car | Extra GPU mem | Trainable params |
|---|---|---|---|---|---|---|---|---|
| Transolver (200 ep) | 0.0773 | 0.0207 | 0.0135 | 0.992 | 58.4 | 665 | 223 MB | 3.86M |
| DeepONet (plain) | 0.307 | 0.101 | 0.215 | 0.274 | 3.6 | 34.5 | 128 MB | 3.72M |
| DeepONet, distilled α=0 | 0.304 | 0.100 | 0.211 | 0.281 | 3.0 | 33.8 | 128 MB | 3.72M |
| DeepONet, distilled α=0.5 | 0.308 | 0.102 | 0.216 | 0.244 | 3.0 | 33.7 | 128 MB | 3.72M |
| Hybrid, slice (enc 200) | 0.137 | 0.067 | 0.027 | 0.961 | 61.7 | 656 | 223 MB | 4.77M (+3.86M frozen) |
| Hybrid, mean/max (enc 200) | 0.144 | 0.066 | 0.031 | 0.955 | 57.8 | 646 | 285 MB | 0.82M (+3.86M frozen) |
| Hybrid, slice (enc 100) | 0.139 | 0.067 | 0.033 | 0.953 | 59.4 | 640 | 223 MB | 4.77M (+3.86M frozen) |

Evidence: `logs/poc-suite-7246417.out` (job 7246417: V100, COMPLETED, `SUITE DONE. failed runs: none`) and `Car-Design-ShapeNetCar/results_poc/`.
The Transolver row reproduces my earlier inference results exactly (same checkpoint). CPU timing used 10 cars.

### Assignment 6 results (1× Quadro RTX 6000)
Rows marked "3 seeds" are mean ± standard deviation over seeds 0, 1 and 2 (seed 0 of the plain DeepONet and of the hybrid is the Assignment 5 run). Other rows are single runs (seed 0).

| Variant | Pressure err | Speed err | Drag err | Spearman ρ | Trainable params |
|---|---|---|---|---|---|
| Plain DeepONet (3 seeds) | 0.316 ± 0.010 | 0.102 ± 0.001 | 0.190 ± 0.024 | 0.31 ± 0.04 | 3.72M |
| Order-invariant branch + resampling (3 seeds) | 0.212 ± 0.0003 | 0.091 ± 0.001 | 0.053 ± 0.001 | 0.89 ± 0.01 | 0.87M |
| 256 sensors (plain branch) | 0.306 | 0.100 | 0.142 | 0.51 | 0.96M |
| 512 sensors (plain branch) | 0.312 | 0.107 | 0.195 | 0.43 | 1.35M |
| 1024 sensors (plain branch) | 0.348 | 0.107 | 0.233 | 0.28 | 2.14M |
| Weight decay 0.01 | 0.306 | 0.100 | 0.215 | 0.26 | 3.72M |
| Dropout 0.1 | 0.243 | 0.103 | 0.097 | 0.67 | 3.72M |
| Early stopping, 80 held-out cars (epoch 10, 709 training cars) | 0.259 | 0.122 | 0.091 | 0.69 | 3.72M |
| Position-only trunk, plain branch | 0.458 | 0.154 | 0.238 | 0.11 | 3.72M |
| Position-only trunk, order-invariant branch | 0.347 | 0.153 | 0.120 | 0.35 | 0.87M |
| Combined: order-invariant + resampling + dropout + weight decay + early stopping (best epoch 40, 709 training cars) | 0.215 | 0.097 | 0.057 | 0.88 | 0.87M |
| Hybrid, mean/max (3 seeds) | 0.144 ± 0.0003 | 0.066 ± 0.001 | 0.030 ± 0.002 | 0.96 ± 0.01 | 0.82M (+3.86M frozen) |

Evidence: `logs/poc-a6-7645729.out` (job 7645729: Quadro RTX 6000, COMPLETED, walltime 1:03:27, `SUITE DONE. failed runs: none`) and the per-run
`metrics.json` and `train_log.json` in `Car-Design-ShapeNetCar/results_a6/`. `Car-Design-ShapeNetCar/results_a6/RESULTS_A6.md` lists every run with its parameters and timings.
Per-epoch learning curves are in `Car-Design-ShapeNetCar/results_a6/figures/`.

### Findings
- **Order-invariant branch is the largest gain.** Pressure error 0.316 → 0.212, drag error 0.190 → 0.053, Spearman 0.31 → 0.89, with 4.3× fewer trainable parameters than the plain DeepONet.
  Seed spread is tiny (pressure std 0.0003), so this is not noise. It still trails Transolver by 2.7× (pressure), 4.4× (speed) and 3.9× (drag error).
- **Overfitting is confirmed.** The plain DeepONet's test pressure error rises from 0.263 (epoch 10) to 0.326 (epoch 40) while training loss falls from 0.58 to 0.21; the held-out training cars show the same trend.
  The order-invariant model improves steadily (0.236 → 0.212) and ends with a much higher training loss (0.50), consistent with less memorisation.
- **Dropout helps; weight decay does not.** Dropout 0.1: pressure 0.243, ρ 0.67. Weight decay 0.01: no change. Early stopping trades a better pressure error (0.259) for a worse speed error (0.122).
- **More sensors do not help.** 256 sensors (0.96M parameters) match 2048 sensors within the seed spread. The order-invariant gain is therefore unlikely to come from fewer parameters alone.
- **Positions alone are not enough.** Removing signed distance and normals from the trunk raises pressure error by 45% (plain branch) and 64% (order-invariant branch). The branch needs only surface points, but the trunk's query features still matter.
- **The fixes do not add up.** The combined model (0.215) is no better than the order-invariant branch alone.
- **Transolver's features carry most of the signal.** The hybrid is stable across seeds (0.144 ± 0.0003) but runs the full Transolver, so it is a diagnostic and not a cheaper model.
- **Cost.** Every DeepONet takes about 34 ms per car on CPU and a median of 4.5 ms on GPU (128 MB extra); the hybrid (a close stand-in for Transolver's cost, since it runs the full Transolver) takes 649 ms and 75 ms (223 MB).
  That is about 19× (CPU) and 17× (GPU) faster for the DeepONets.
- **Distillation did not help (Assignment 5).** The three plain/distilled variants differ by about 1% in pressure error, and the teacher was trained on the same cars.

### Limitations
- One data split (fold 0) and one seed for most rows. Three seeds cover the plain DeepONet, the order-invariant model and the hybrid. Sensor-count differences (0.306 to 0.348) are about as large as three times the plain model's seed spread (0.010), so I read no trend into them.
- The order-invariant branch and per-step resampling were switched on together, so their separate contributions are unknown.
- The early-stopping and combined runs train on 709 cars (80 held out), not 789.
- All A6 runs use 40 epochs. The order-invariant model is still improving slowly at epoch 40 (0.2141 at epoch 30, 0.2118 at epoch 40), so it may not have converged.
- Timing: Assignment 5 used a V100 and Assignment 6 a Quadro RTX 6000, so speed and memory are only comparable within one job. This job did not time Transolver itself (the hybrid stands in for it).
  GPU times use precomputed inputs (they exclude building the model inputs; for Transolver, the 7-value node features come from the one-time 1.5 hour preprocessing and are not included in any timing).
  CPU times include building the DeepONet branch input. Single GPU timings are noisy on the RTX 6000 (4.1 to 29 ms for same-size models), so the median is reported.
- The DeepONet branch encodes the car from a surface point cloud, but the trunk's query features (signed distance and normals) still come from the dataset. Computing them from the surface alone, and its cost, is not measured.
- Results are for one simulated dataset; nothing was tested on real vehicles or other PDE problems.

### Status and how to continue
Done: both experiment suites, logs, per-run metrics and a summary script. Open questions, in order of expected value:
1. Separate the two changes: a flat branch with `--resample`, and `--branch pointnet` without it (`--resample` and `--branch` are independent flags, so these are one-line additions to `SUITE_A6`).
2. Train longer (for example `--epochs 100`) and repeat on other folds (`--fold_id`).
3. Try stronger point encoders (PointNet++, DGCNN, a set-Transformer) by replacing `PointNetBranch` in `hybrid_deeponet.py`.
4. Compute signed distance and normals from the surface mesh at query points, and time the full pipeline against Transolver on the same GPU.
5. Retry distillation with the better branch as the student and a teacher that was not trained on the same cars.

Where to start in the code: `SUITE_A6` (experiment list), `PointNetBranch` and `DeepONet` (models), `branch_from_pts` (sensor sampling), `train_head` (training, optimizer, held-out selection), `evaluate` and the timing helpers (metrics).
Add a new variant by adding a dict to `SUITE_A6` and a matching suffix in `run_name`.

## Troubleshooting Log
- **Jobs 7246226 and 7246261 were allocated AMD GPUs, so PyTorch could not use a GPU.** Both logs show `gres/gpu:mi210`
  (an AMD MI210), and both jobs ended within a couple of minutes (2 min 17 s and 1 min 4 s). A plain GPU request on `ice-gpu` can land on an AMD
  node, and the CUDA build of PyTorch cannot use it. Fix: added `-C 'cuda12|cuda13'` to `sbatch`, as in PACE's documentation, which allocated a
  Tesla V100 (job 7246417) that completed all 7 runs. Always check for `cuda available: True` near the top of the log right after a job starts.
  Evidence: `logs/poc-suite-7246226.out`, `logs/poc-suite-7246261.out`, and the successful run in `logs/poc-suite-7246417.out`.
- **Test-set size.** An earlier version of this README said 107 test cars. Fold 0 of the dataset loader has 100 test cars (789 train + 100 test = 889), and 100 is what every result uses.
- **Assignment 6 job (7645729)** got a Quadro RTX 6000 with the same constraint and finished without errors. `submit_poc.sh` originally lacked the `-C` constraint; it is now included.

## Notes
- For execution evidence, see the `logs/` folder: job 7246417 holds the Assignment 5 results, 7645729 holds the Assignment 6 results, and 7246226 and 7246261 document the GPU allocation failure.
- The Transolver weights are my own (100 and 200 epochs); no pretrained weights were available from the authors.

## License
MIT License.
This repository reuses code from thuml/Transolver, which is released under the license in the `LICENSE` file at the top level of this repo.
My additions (`hybrid_deeponet.py`, `summarize_results.py`, job scripts, logs, and documentation) are provided under the same terms.

## Credits
- Transolver paper: https://arxiv.org/abs/2402.02366
- DeepONet paper: https://doi.org/10.1038/s42256-021-00302-5
- PointNet paper (idea behind the order-invariant branch): https://arxiv.org/abs/1612.00593
- Dataset: http://www.nobuyuki-umetani.com/publication/mlcfd_data.zip (Umetani and Bickel, SIGGRAPH 2018)
- Source repos: https://github.com/Magical452/Transolver-Car and https://github.com/thuml/Transolver
- Used Claude for code drafting, README writing and troubleshooting. I ran every job and checked the numbers against the logs.
- Citations:
```
@inproceedings{wu2024Transolver,
  title={Transolver: A Fast Transformer Solver for PDEs on General Geometries},
  author={Haixu Wu and Huakun Luo and Haowen Wang and Jianmin Wang and Mingsheng Long},
  booktitle={International Conference on Machine Learning},
  year={2024}
}
```
```
@article{lu2021learning,
  title   = {Learning nonlinear operators via {DeepONet} based on the universal approximation theorem of operators},
  author  = {Lu, Lu and Jin, Pengzhan and Pang, Guofei and Zhang, Zhongqiang and Karniadakis, George Em},
  journal = {Nature Machine Intelligence},
  volume  = {3},
  number  = {3},
  pages   = {218--229},
  year    = {2021}
}
```