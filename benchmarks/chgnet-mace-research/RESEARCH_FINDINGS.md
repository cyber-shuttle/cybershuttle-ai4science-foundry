# CHGNet and MACE-MP comparison

Sreekara Dandibhotla · CyberShuttle AI4Science Foundry · Assignment 6

In Assignment 5, the models had similar force MAEs on 24 MPtrj frames, but they disagreed more as I displaced the silicon atoms. The structure with the largest disagreement had a 1.879 Å Si–Si separation. I wanted to see what happened when I shortened one bond on purpose and whether the same disagreement metric tracked force error on structures with DFT labels. [Assignment 5 results](EXPERIMENT_REPORT.md) · [Original inference PR](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/50)

## Models

I used CHGNet 0.3.0 with `chgnet==0.4.2` and MACE-MP-0 medium with `mace-torch==0.3.12`. CHGNet uses a crystal graph with bond and angle information and learns site magnetic moments during training. MACE uses equivariant many-body message passing. I ran MACE through ASE/e3nn in float32. [CHGNet paper](https://doi.org/10.1038/s42256-023-00716-3) · [MACE architecture](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4916725a79495066928869735a248981-Abstract-Conference.html) · [MACE-MP paper](https://arxiv.org/abs/2401.00096)

Both adapters get the same periodic structure. The ASE conversion checks atom order, positions, lattice vectors, and periodic flags. Each adapter returns total energy, energy per atom, forces in eV/Å, and tension-positive stress in GPa. The [inference code](scripts/unified_inference.py) normalizes those outputs and checks their shapes.

## Silicon bond sweep

I started with the same eight-atom diamond Si cell and 5.43 Å lattice constant. The input script selected sites 0 and 1, using periodic image `[0, 0, 0]` for site 1. It moved the two atoms equally toward the bond midpoint, with the other atoms and lattice fixed. The selected separation and the global periodic minimum matched all 16 targets within 10⁻⁸ Å. Each model's relative energy uses its own pristine prediction as zero. [Input script](scripts/potential_comparison_inputs.py)

Both models ran on all 16 structures. The mean difference between atomic force vectors stayed below 0.10 eV/Å through 2.051 Å. It jumped to 0.279 eV/Å at 2.001 Å and reached 2.837 eV/Å at 1.600 Å. There was a dip from 1.959 to 1.711 eV/Å between 1.750 and 1.700 Å.

| Si–Si (Å) | CHGNet ΔE (meV/atom) | MACE ΔE (meV/atom) | CHGNet mean force (eV/Å) | MACE mean force (eV/Å) | Disagreement (eV/Å) |
|---:|---:|---:|---:|---:|---:|
| 2.351 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000006 |
| 2.051 | 57.7 | 61.1 | 1.180 | 1.128 | 0.082 |
| 2.001 | 90.7 | 89.8 | 1.669 | 1.429 | 0.279 |
| 1.901 | 193.0 | 172.2 | 2.881 | 2.206 | 0.835 |
| 1.750 | 476.7 | 382.1 | 5.619 | 3.969 | 1.959 |
| 1.700 | 618.2 | 483.6 | 6.130 | 4.815 | 1.711 |
| 1.600 | 992.7 | 762.7 | 9.795 | 7.434 | 2.837 |

At 1.600 Å, the maximum force norm was 37.87 eV/Å for CHGNet and 27.77 eV/Å for MACE. Their mean normal stresses were −17.23 and −11.56 GPa. Moving the pair also changes its geometry with nearby atoms. This path has no DFT labels, so I can measure how the predictions diverge but can't tell which model is closer to DFT. [Sweep CSV](results/assignment-6/analysis-7644711/silicon_bond_sweep.csv) · [Figure](results/assignment-6/analysis-7644711/silicon_bond_sweep.pdf)

## Does disagreement track DFT error?

I kept one frame per material from MPtrj v2 using seed 42. The sampler found 131,483 eligible materials out of 145,923 and kept the 200 lowest hash ranks. The original 24 frames are the first 24 records in the expanded sample. [Sampling rules and archive hash](README.md#get-the-inputs) · [MPtrj v2](https://doi.org/10.6084/m9.figshare.23713842.v2)

For each structure, I took the Euclidean difference between two force vectors at each atom and averaged across atoms. I used that same calculation for CHGNet versus MACE and for each model versus DFT. Each structure had equal weight in the correlations. I resampled the paired material rows 2,000 times with seed 42.

| Cohort | CHGNet Pearson | CHGNet Spearman | MACE Pearson | MACE Spearman |
|---|---:|---:|---:|---:|
| 200 materials | 0.867 | 0.795 | 0.887 | 0.785 |
| 24 nested frames | 0.625 | 0.792 | 0.632 | 0.873 |
| 24 historical frames | 0.625 | 0.792 | 0.632 | 0.873 |

Across 200 materials, the median disagreement was 0.0656 eV/Å. Median DFT error was 0.0711 eV/Å for CHGNet and 0.0623 eV/Å for MACE. The 95% bootstrap intervals for Spearman were 0.704–0.864 and 0.699–0.851, respectively. The Pearson intervals were 0.539–0.950 and 0.559–0.963. Both models trained on MPtrj, and I did not verify the training split for these frames. These correlations are for this sample. [Per-structure CSV](results/assignment-6/analysis-7644711/mptrj_200.csv) · [Correlations and intervals](results/assignment-6/analysis-7644711/correlations.csv) · [Scatter plot](results/assignment-6/analysis-7644711/disagreement_vs_dft.pdf)

| Disagreement quartile | CHGNet median DFT error (eV/Å) | MACE median DFT error (eV/Å) |
|---|---:|---:|
| 1, lowest disagreement | 0.00336 | 0.00146 |
| 2 | 0.05238 | 0.05504 |
| 3 | 0.08144 | 0.07568 |
| 4, highest disagreement | 0.13790 | 0.15034 |

Each quartile has 50 frames, sorted by disagreement with material ID breaking ties. Two frames in the bottom disagreement quartile were in the top DFT-error quartile for both models. That's the main case where I'd want another check before trusting agreement. [Quartile CSV](results/assignment-6/analysis-7644711/disagreement_quartiles.csv) · [Full 24-frame comparison](results/assignment-6/analysis-7644711/mptrj_nested_24.csv)

| Frame | Disagreement (eV/Å) | CHGNet DFT error (eV/Å) | MACE DFT error (eV/Å) |
|---|---:|---:|---:|
| `mp-1093870-1-0` | 0.02018 | 0.32631 | 0.34648 |
| `mp-1216316-0-0` | 0.00866 | 0.15118 | 0.14253 |

## GPU timings

I ran six pairs of fresh processes on one Quadro RTX 6000 and alternated which model went first. Each process warmed up on three inputs and made three CUDA-synchronized calls per frame. I took the median of the three repeats, then calculated the median and P90 across the original 24 frames. Initialization times include backend import and model loading after CUDA context setup. Peak allocation is PyTorch's post-warmup counter. [Timing code](scripts/potential_comparison_analysis.py)

| Model | Metric | Assignment 5 | Six-trial median (range) |
|---|---|---:|---:|
| CHGNet | Median latency (ms) | 41.06 | 41.83 (41.44–42.13) |
| CHGNet | P90 latency (ms) | 50.22 | 50.94 (50.46–51.18) |
| CHGNet | Initialization (s) | 1.726 | 1.774 (1.734–1.804) |
| CHGNet | Peak allocated (MiB) | 585.18 | 585.18 (585.18–585.18) |
| MACE-MP-0 | Median latency (ms) | 30.30 | 30.36 (30.04–30.58) |
| MACE-MP-0 | P90 latency (ms) | 33.21 | 33.37 (33.05–33.66) |
| MACE-MP-0 | Initialization (s) | 3.577 | 3.640 (3.565–3.647) |
| MACE-MP-0 | Peak allocated (MiB) | 322.90 | 322.90 (322.90–322.90) |

MACE had lower median and P90 latency in all six pairs. The first-versus-second differences in median latency were 0.24 ms for CHGNet and 0.29 ms for MACE. I only used one allocation for these trials, so the comparison is specific to this workload and GPU. [Trial CSV](results/assignment-6/analysis-7644711/gpu_trials.csv) · [Variation by order](results/assignment-6/analysis-7644711/gpu_variation.csv) · [Figure](results/assignment-6/analysis-7644711/gpu_timing.pdf)

## ICE jobs

All four jobs completed with exit code `0:0`. The test and analysis job passed **19 tests in 30.40 s**. The GPU jobs verified both checkpoint hashes. [Accounting](results/assignment-6/slurm_accounting.txt) · [Test output](results/assignment-6/analysis-7644711/pytest.txt) · [Raw predictions, logs, and hashes](evidence/ice-runs.zip)

| Job | What ran | Elapsed |
|---:|---|---:|
| 7644652 | Sampled the pinned MPtrj archive and checked the original 24 records | 7m 56s |
| 7644678 | Silicon sweep and six timing pairs | 6m 07s |
| 7644679 | Both models on 200 MPtrj frames | 42s |
| 7644711 | Artifact checks, tests, analysis, and plots | 57s |

## What I'd run next

I'd add DFT single points around 2.00 Å, where the silicon curves start to separate, and near 1.60 Å, where the gap is largest. For the disagreement check, I'd use materials screened against both training sets and measure how often a warning threshold misses high-error frames. I'd also repeat the timing pairs on separate allocations of the same GPU type.
