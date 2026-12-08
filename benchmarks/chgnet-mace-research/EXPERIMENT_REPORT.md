# Assignment 5 · Unified CHGNet and MACE-MP inference

## Research question

Can two pretrained interatomic potentials use identical crystal inputs and a common
evaluation pipeline? How do their DFT errors, inference costs, and responses to
controlled silicon displacements compare?

## Model and data provenance

| Item | Identity |
|---|---|
| CHGNet | `chgnet==0.4.2`, checkpoint `0.3.0`, `chgnet_0.3.0_e29f68s314m37.pth.tar` |
| CHGNet SHA-256 | `d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1` |
| MACE-MP | `mace-torch==0.3.12`, MACE-MP-0 medium, `2023-12-03-mace-128-L1_epoch-199.model` |
| MACE-MP SHA-256 | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` |
| DFT reference | MPtrj 2022.9, Figshare article 23713842 v2, file 41619375 |
| Benchmark subset | 24 frames from 24 materials, seed 42, `inputs/mptrj_subset.json` |
| Subset SHA-256 | `074b888bee51ee86e1a588ce4a87da43bbd0c91e77653858952abaf9f5769a87` |

Both checkpoints were used as published with pretrained weights. The MACE
calculator casts its float64 checkpoint to float32 and uses the standard e3nn
execution path. The MACE virtual environment inherits Python 3.11, PyTorch 2.5.1
(CUDA build 12.4), ASE 3.26.0, pymatgen 2025.1.9 and NumPy 1.26.4 from the existing
CHGNet environment. Only the new virtual environment receives MACE packages.
The two environment snapshots, GPU driver and commands are recorded in the
[run directory](results/assignment-5/unified-7389684/).
[CHGNet checkpoint](https://github.com/CederGroupHub/chgnet/tree/main/chgnet/pretrained/0.3.0) ·
[MACE-MP release](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0) ·
[MPtrj data](https://doi.org/10.6084/m9.figshare.23713842.v2)

## Implementation and measurement

- **Structure.** Both adapters deserialize the same ordered, fully periodic
  `pymatgen.Structure`. CHGNet accepts it directly. MACE uses ASE, with explicit
  checks on species order, Cartesian positions, lattice vectors and periodic flags.
  The suite is generated once and predictions carry the input file SHA-256.
- **Prediction contract.** Each model returns total eV, eV/atom, Cartesian
  (N × 3) forces in eV/Å, and symmetric (3 × 3) tension-positive stress in
  GPa. CHGNet's energy is intensive and MACE's is extensive. The MACE adapter
  uses ASE's full Cartesian stress and divides eV/Å³ by `ase.units.GPa`.
  MPtrj reference stress is compression-positive VASP kbar and is multiplied by
  −0.1. The common task covers energy, force and stress. CHGNet's additional
  magnetic-moment output remains available through the original workflow.
  [CHGNet stress calculation](https://github.com/CederGroupHub/chgnet/blob/main/chgnet/model/model.py) ·
  [CHGNet VASP label conversion](https://github.com/CederGroupHub/chgnet/blob/main/chgnet/data/dataset.py) ·
  [ASE stress API](https://docs.ase-lib.org/_modules/ase/atoms.html)
- **Energy convention.** The subset carries MP2020-corrected `energy_per_atom`,
  which is compatible with CHGNet. MACE-MP learns raw VASP energies, so its
  absolute energy MAE is omitted. For fixed-composition silicon, each model's
  change is measured relative to its own pristine prediction.
  [CHGNet paper](https://doi.org/10.1038/s42256-023-00716-3) ·
  [MACE energy convention](https://github.com/ACEsuit/mace#pretrained-foundation-models)
- **Benchmark.** Both models ran sequentially in separate processes on the same
  Quadro RTX 6000 allocation (four CPU threads, 16 GiB host memory, driver
  580.178.04). Initialization includes backend import and model loading in a fresh
  process after CUDA context initialization. Three benchmark frames warm each
  model before timings. Each frame then receives three synchronized E/F/stress
  calls. The median per frame contributes one value to the across-frame median
  and 90th percentile. Timings include model-specific graph setup, MACE's ASE
  conversion and output normalization. Clearing the ASE cache before each repeated
  prediction ensures identical inputs still invoke the model. Peak allocated GPU
  bytes are measured with PyTorch's allocator after warm-up and include live model
  tensors. CUDA context, non-PyTorch allocations and the initialization peak are
  outside that measurement.
- **Perturbations.** The pristine eight-atom diamond Si cell has a 5.43 Å lattice
  constant. NumPy generates independent Gaussian displacement patterns for seeds
  42–46. Subtracting the mean displacement removes rigid translation. The same
  direction for each seed is scaled to RMS magnitudes 0.025, 0.05, 0.10, 0.15,
  0.20, 0.25, and 0.30 Å. One common zero-displacement reference gives 36 inputs
  total. Force disagreement is the atom mean of the norm of each between-model
  force-vector difference.

## Measurements on November 27, 2026

### Silicon compatibility

Both models evaluated all seven smoke configurations and passed five checks.
The base configuration is the saved silicon geometry from the original
contribution. Translating the whole cell changed neither model's energy at the
reported precision. Net-force norms were below (7 × 10⁻⁸) eV/Å.
Finite-difference force used a ±0.005 Å perturbation of atom 0. The stress check
compared the mean normal stress with (dE/dV) around a 2% expansion of each
lattice vector. Agreement of positive analytic and numerical stress verifies
the normalized tensile sign and scale in the silicon test.

| Check | CHGNet analytic / finite difference | MACE-MP analytic / finite difference |
|---|---:|---:|
| Force on atom 0 along x (eV/Å) | −0.308168 / −0.307083 | −0.236856 / −0.236893 |
| Mean normal stress (GPa) | 2.412481 / 2.411883 | 2.985303 / 2.985500 |

### Matched MPtrj benchmark

| Model | Success / failure | Force MAE (meV/Å) | Stress MAE (GPa) | Energy MAE (meV/atom) | Init (s) | Median / P90 (ms) | Peak allocated (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CHGNet | 24 / 0 | 49.162 | 0.205 | 23.818 | 1.726 | 41.063 / 50.224 | 585.182 |
| MACE-MP | 24 / 0 | 48.791 | 0.265 | — | 3.577 | 30.302 / 33.213 | 322.901 |

Each model had a 100% success rate. The MAEs pool 1,719 force components and
216 stress components across the same 24 frames. Energy MAE for CHGNet uses
24 per-atom energy labels. Force MAE differed by only 0.37 meV/Å, and CHGNet
had the lower stress MAE by 0.060 GPa. MACE-MP took about twice as long to
initialize. In this allocation its median inference latency was 26% lower
and its PyTorch peak allocation was 45% lower. These are measurements of the
selected checkpoints and adapter paths on this hardware. The [comparison
JSON](results/assignment-5/unified-7389684/comparison.json) provides full
precision, common frame IDs and allocator counters.

The October 10 CHGNet-only run is historical evidence from an A40 job. It
reported 24/24 predictions, 23.8183 meV/atom energy MAE, 49.1620 meV/Å force
MAE, 0.20542 GPa stress MAE and 0.031503 μB magnetic-moment MAE. The table
above uses newly measured predictions and a common three-property task.
[Original run report](docs/run_report.md)

### Silicon displacement response

Both models produced finite E/F/stress outputs on all 36 structures. Energy
relative to pristine silicon increased at each tested step for every seed in
both models. The seed-mean force disagreement rose from 0.157 eV/Å at 0.10 Å
to 1.230 eV/Å at 0.30 Å. At 0.30 Å the range across seeds was 0.340–2.122 eV/Å.
Seed 45, which gave the largest disagreement at this displacement, also gave
the shortest Si–Si separation of the five seeds, 1.879 Å versus 2.351 Å in the
pristine cell. This is a single observed association that could motivate a
distance-controlled follow-up.

| RMS displacement (Å) | CHGNet ΔE (meV/atom) | MACE-MP ΔE (meV/atom) | CHGNet mean force (eV/Å) | MACE-MP mean force (eV/Å) | Mean force disagreement (eV/Å) |
|---|---:|---:|---:|---:|---:|
| 0.10 | 40.29 | 41.84 | 0.837 | 0.978 | 0.157 |
| 0.20 | 162.17 | 177.45 | 2.219 | 2.256 | 0.195 |
| 0.30 | 426.26 | 410.20 | 4.844 | 3.727 | 1.230 |

Values in this table are means across seeds. Lines in the figure show the
means and shading shows the observed minimum to maximum across seeds.
The displaced silicon data have no DFT labels and measure model agreement
and numerical stability only.
[Per-seed data](results/assignment-5/unified-7389684/perturbation.csv) ·
[Vector PDF](results/assignment-5/unified-7389684/silicon_response.pdf)

![Silicon relative energy, mean atomic force and cross-model force disagreement across displacement magnitudes](results/assignment-5/unified-7389684/silicon_response.png)

## Execution evidence

- CPU preparation job `7389649` completed in 3m 37s on `coc-cpu`. GPU job
  `7389684` completed in 1m 49s on `coc-gpu`, with exit code `0:0` for both.
  Both used `coc-ice`. The setup and GPU stderr logs record the e3nn and
  PyTorch checkpoint-loading warnings. MACE reported the float32 conversion
  and ran without optional cuEquivariance.
  [Slurm accounting](results/assignment-5/unified-7389684/slurm_accounting.txt) ·
  [Slurm logs](results/assignment-5/logs/)
- All 13 local unit tests passed. The archived source and artifact checksums
  verify the executed scripts and retrieved raw results.
  [Artifact checksums](results/assignment-5/unified-7389684/artifact_checksums.sha256) ·
  [Reproduction commands](README.md#reproduce-on-ice)

## Limitations and next experiments

The benchmark covers 24 frames and both checkpoint families trained on MPtrj.
The results quantify agreement with archived labels on this subset, with
possible training overlap. A database of new structures and matching DFT
settings would be needed to estimate generalization. One GPU allocation and
sequential model order make elapsed time sensitive to system state and startup
effects. Repeating across GPU types and alternating model order would improve
the performance comparison. Silicon covers a single composition, cell size
and local displacement regime. DFT single points along those displacements
would establish predictive accuracy and could support further checks on
high-displacement behavior and force directions.

## Contributions

Sreekara Dandibhotla established the original CHGNet workflow, selected the
research direction and provided authorized cluster access. Codex assisted with
the unified implementation, tests, Slurm execution, analysis and report in this
experimental branch. The original CHGNet implementation, environment and
historical run evidence were reused as the baseline. The MACE CPU configuration
was pinned from the resolved environment after setup, and the checkpoint hash
from that download was added as a verification requirement for reproduction.
[Original contribution PR](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/50)
