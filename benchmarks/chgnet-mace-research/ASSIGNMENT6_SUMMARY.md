# Where two interatomic potentials agree

**Sreekara Dandibhotla** · CyberShuttle AI4Science Foundry · December 8, 2026

[Original inference PR #50](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/50) ·
[Research PR #65](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/65) ·
[Reproduction guide](README.md) ·
[Assignment 5 report](EXPERIMENT_REPORT.md)

## Research question

Can disagreement between two pretrained interatomic potentials help decide
which force predictions deserve expensive DFT verification? The study
compares response along a controlled Si–Si compression path, disagreement
against archived DFT force errors, and timing stability when model order
changes. Assignment 5 found similar component-wise force MAEs
on 24 MPtrj frames and increasing disagreement as random silicon displacements
grew. Its mean disagreement increased from 0.157 eV/Å at 0.10 Å RMS
displacement to 1.230 eV/Å at 0.30 Å. The most divergent structure had a
minimum Si–Si distance of 1.879 Å. Changing many bonds and angles at once
motivated a controlled compression study.

## Architecture and prediction contract

| Model | Architecture and checkpoint |
|---|---|
| CHGNet | Crystal atom and bond graphs model local geometric environments. Site magnetic moment supervision during training adds information about electronic environments. The run used the CHGNet 0.4.2 package and official 0.3.0 weights. |
| MACE-MP | Higher-order equivariant message passing represents many-body local interactions with geometric symmetry. MACE-Torch 0.3.12 loaded the MACE-MP-0 medium checkpoint and evaluated through ASE/e3nn in float32. |

One serialized periodic Pymatgen structure drives both adapters. The ASE
adapter checks species order, positions, cell, and periodic flags. Both
return total energy in eV, energy per atom, Cartesian forces in eV/Å, and
Cartesian tension-positive stress in GPa. CHGNet returns an intensive
energy. MACE returns a total energy and ASE stress in eV/Å³. The adapters
normalize units and validate force and stress shapes. Assignment 5 checked
translation, net force, and finite-difference derivatives. The silicon scan
uses each model's independent pristine energy zero.

## Methods

### Controlled silicon

Reuse the original 8-atom, 5.43 Å cubic diamond Si cell. The pair is selected
from the closest periodic neighbors, breaking ties by atom indices.
Move both atoms equal distances toward the minimum-image midpoint and hold
the other six sites and all lattice vectors fixed. Generate 16 evenly
spaced target distances from approximately 2.351 Å to 1.600 Å. For each
structure, independently compare the specified-image bond, minimum-image
bond, and cell's global periodic minimum to the target at tolerance
(10^{-8}) Å. Record relative energies, mean and maximum force norms,
both moved-site norms, six stress tensor components, the mean normal stress,
and between-model force disagreement.

### Disagreement versus DFT force error

Stream the MPtrj v2 archive (Figshare file 41619375). Take the
lexicographically first eligible frame per material with 2–64 sites and
available energy, force, and stress labels. Keep the 200 lowest SHA-256
ranks of `42:<material_id>`. Of 145,923 material IDs, 131,483 met the
selection criteria. The expanded sample reproduced the first 24 frame
records exactly. The original and expanded subsets have SHA-256 digests
`074b888bee51ee86e1a588ce4a87da43bbd0c91e77653858952abaf9f5769a87` and
`0f8eba968d1e43c1c35fe9541152a0cc282916fb5b848bc6d151fed87e6a1777`.
The source archive SHA-256 is
`05a675acd4f17a1dadd8a4ea6ea79fe58d3ffb28ca20277383b8f990d4787cf6`.

For a structure with (N) atoms, both disagreement and DFT error are the
mean of (N) Euclidean force-vector differences. For disagreement, compare
CHGNet and MACE. For error, compare each model with DFT. Each structure has
equal weight. The ancillary component MAEs in the CSV use absolute
component differences and support comparison with historical metrics.

Compute Pearson and Spearman coefficients, with descriptive percentile
intervals from 2,000 paired material resamples (seed 42). For the quartile
comparison, sort structures by disagreement, breaking ties by material ID.
Flag structures that land in the lowest disagreement quartile and the
highest DFT error quartile of at least one model. Reapply the protocol to
the nested 24 and the historical Assignment 5 predictions independently.

### Timing reproducibility

Run six fresh-process trial pairs on the same Quadro RTX 6000 allocation.
Begin with MACE first and alternate the order. Use the original 24
benchmark frames and checkpoint digests. Each process initializes a CUDA
context, times backend import and model loading, warms up on three frames,
resets peak allocated memory, then times three synchronized calls per frame.
The across-frame median and P90 use one median-of-three per frame.
MACE clears the ASE result cache on every call. Peak allocation includes live
model tensors and excludes the CUDA context, allocations outside PyTorch,
and initialization peak.

## Results

### Silicon compression

The selected pair was sites 0 and 1 with image `[0, 0, 0]` for site 1. Both
adapters evaluated all 16 structures. Pair distance and global minimum
coincided, from 2.351259 to 1.600000 Å. Disagreement remained below 0.10 eV/Å
through 2.051 Å, then reached 0.279 eV/Å at 2.001 Å and 2.837 eV/Å at
1.600 Å. The response was nonmonotonic, including a decline from 1.959 to
1.711 eV/Å when the bond shortened from 1.750 to 1.700 Å.

| Si–Si (Å) | CHGNet ΔE (meV/atom) | MACE ΔE (meV/atom) | CHGNet mean force (eV/Å) | MACE mean force (eV/Å) | Force disagreement (eV/Å) |
|---:|---:|---:|---:|---:|---:|
| 2.351 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000006 |
| 2.051 | 57.7 | 61.1 | 1.180 | 1.128 | 0.082 |
| 2.001 | 90.7 | 89.8 | 1.669 | 1.429 | 0.279 |
| 1.901 | 193.0 | 172.2 | 2.881 | 2.206 | 0.835 |
| 1.750 | 476.7 | 382.1 | 5.619 | 3.969 | 1.959 |
| 1.700 | 618.2 | 483.6 | 6.130 | 4.815 | 1.711 |
| 1.600 | 992.7 | 762.7 | 9.795 | 7.434 | 2.837 |

At 1.600 Å CHGNet and MACE respectively predicted maximum atomic force
norms of 37.87 and 27.77 eV/Å and mean normal stresses of −17.23 and
−11.56 GPa. These results associate short bonds on this path with larger
differences between the learned responses.

### MPtrj force disagreement and DFT error

Both models finished all 200 materials. CHGNet and MACE respectively had
median per-structure DFT force errors of 0.0711 and 0.0623 eV/Å. The 200-frame
median force disagreement was 0.0656 eV/Å. The 24-frame comparison is nested
within the 200-frame one and the historical 24 predictions give essentially
the same correlations as the new predictions on those frames.

| Cohort | CHGNet Pearson | CHGNet Spearman | MACE Pearson | MACE Spearman |
|---|---:|---:|---:|---:|
| 200 materials | 0.867 | 0.795 | 0.887 | 0.785 |
| 24 nested frames | 0.625 | 0.792 | 0.632 | 0.873 |
| 24 historical Assignment 5 frames | 0.625 | 0.792 | 0.632 | 0.873 |


For the 200-material cohort, the descriptive 95% bootstrap intervals for
CHGNet and MACE respectively were 0.539–0.950 and 0.559–0.963 for Pearson
and 0.704–0.864 and 0.699–0.851 for Spearman. The Pearson intervals were
wider, indicating that the magnitude of the linear association was less
stable than the rank association under resampling.

| Disagreement quartile | Frames | Disagreement range (eV/Å) | CHGNet median DFT error (eV/Å) | MACE median DFT error (eV/Å) |
|---|---:|---:|---:|---:|
| 1 | 50 | 0.00000–0.03158 | 0.00336 | 0.00146 |
| 2 | 50 | 0.03237–0.06544 | 0.05238 | 0.05504 |
| 3 | 50 | 0.06584–0.10069 | 0.08144 | 0.07568 |
| 4 | 50 | 0.10382–1.88874 | 0.13790 | 0.15034 |

Two of the 50 lowest-disagreement frames ranked in the highest DFT error
quartile for both models. Their low disagreement would have missed them
under a rule that only checks high-disagreement structures.

| Frame | Composition | Disagreement (eV/Å) | CHGNet DFT error (eV/Å) | MACE DFT error (eV/Å) |
|---|---|---:|---:|---:|
| `mp-1093870-1-0` | Ta, 2 Re, Mo | 0.02018 | 0.32631 | 0.34648 |
| `mp-1216316-0-0` | U, Co, Ni, 2 Ge | 0.00866 | 0.15118 | 0.14253 |

### Performance reproducibility

The core job used one Quadro RTX 6000 (CUDA build 12.4, four CPU threads)
for the silicon and six paired timing trials. Both models succeeded on all
24 frames in every pair. The baseline hardware model, software versions,
reference input digest, checkpoint digests, and timing protocol matched.
The first model was MACE in trials 1, 3 and 5, and CHGNet in trials 2, 4
and 6.

| Model | Metric | Assignment 5 | Assignment 6 trial median | Trial range | Sample SD |
|---|---|---:|---:|---:|---:|
| CHGNet | Median latency (ms) | 41.06 | 41.83 | 41.44–42.13 | 0.252 |
| CHGNet | P90 latency (ms) | 50.22 | 50.94 | 50.46–51.18 | 0.294 |
| CHGNet | Initialization (s) | 1.726 | 1.774 | 1.734–1.804 | 0.026 |
| CHGNet | Peak allocation (MiB) | 585.18 | 585.18 | 585.18–585.18 | 0 |
| MACE-MP-0 | Median latency (ms) | 30.30 | 30.36 | 30.04–30.58 | 0.224 |
| MACE-MP-0 | P90 latency (ms) | 33.21 | 33.37 | 33.05–33.66 | 0.290 |
| MACE-MP-0 | Initialization (s) | 3.577 | 3.640 | 3.565–3.647 | 0.034 |
| MACE-MP-0 | Peak allocation (MiB) | 322.90 | 322.90 | 322.90–322.90 | 0 |

Median latency when run first versus second was 42.05 versus 41.81 ms
for CHGNet and 30.51 versus 30.22 ms for MACE. MACE was faster by median and
P90 inference time in all six pairs, used less PyTorch-allocated memory,
and took longer to initialize. The observed order shifts were smaller than
the gaps between models. This comparison is specific to the GPU and measured
structures.

## Evidence and reproducibility

All four Assignment 6 Slurm allocations completed with exit code `0:0`.
The analysis job ran the original and new unit tests. **19 passed in 30.40 s.**

| Ice job | Workload | Elapsed |
|---:|---|---:|
| 7644652 | Stream 12.19 GB MPtrj archive, verify checksum and frame nesting | 7 min 56 s |
| 7644678 | Both silicon sweeps and six fresh-process timing pairs on a Quadro RTX 6000 | 6 min 7 s |
| 7644679 | Both 200-structure inference runs on a Quadro RTX 6000 | 42 s |
| 7644711 | Verify artifact checksums, run tests, analyze results, and plot | 57 s |

The run reused the pinned Python 3.11 environments and checkpoint files
from Assignment 5. The GPU jobs verified CHGNet checkpoint SHA-256
`d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1`
and MACE-MP checkpoint SHA-256
`01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`.
The large archive was reused from scratch. GPU queue delays briefly
reflected Slurm's QoS GPU resource limit. The MACE process used the
standard e3nn path and emitted dependency warnings when loading the
pinned checkpoint. All requested structures completed.

| Report evidence | File |
|---|---|
| Si distance, energy, force, stress and disagreement | [CSV](results/assignment-6/analysis-7644711/silicon_bond_sweep.csv) · [Figure PDF](results/assignment-6/analysis-7644711/silicon_bond_sweep.pdf) |
| Per-structure errors on 200 frames | [CSV](results/assignment-6/analysis-7644711/mptrj_200.csv) · [Scatter PDF](results/assignment-6/analysis-7644711/disagreement_vs_dft.pdf) |
| Original cohorts | [Nested CSV](results/assignment-6/analysis-7644711/mptrj_nested_24.csv) · [Historical CSV](results/assignment-6/analysis-7644711/mptrj_historical_24.csv) |
| Correlations, quartile errors and missed high-error frames | [Correlations CSV](results/assignment-6/analysis-7644711/correlations.csv) · [Quartile CSV](results/assignment-6/analysis-7644711/disagreement_quartiles.csv) · [High-error frames CSV](results/assignment-6/analysis-7644711/high_error_low_disagreement.csv) |
| Timing measurements and between-trial variation | [Trial CSV](results/assignment-6/analysis-7644711/gpu_trials.csv) · [Variation CSV](results/assignment-6/analysis-7644711/gpu_variation.csv) · [Timing PDF](results/assignment-6/analysis-7644711/gpu_timing.pdf) |
| Execution and verification | [Slurm accounting](results/assignment-6/slurm_accounting.txt) · [Job logs](results/assignment-6/logs/) · [Tests](results/assignment-6/analysis-7644711/pytest.txt) |

The primary implementation is in `scripts/unified_inference.py`,
`scripts/assignment6_inputs.py`, and `scripts/assignment6_analyze.py`.
The [reproduction guide](README.md) documents environment creation,
dataset acquisition, and exact Slurm commands.

## Interpretation and study limits

- **Physical domain.** The silicon experiment probes 16 correlated points on
  one path. Displacing two atoms also modifies their other neighbor distances
  and angles. DFT single points would be needed to judge force accuracy,
  the energy curve or the physical stress response.
- **Force-error diagnostic.** Both checkpoints trained on MPtrj. Frame-level
  train/test membership was unverified. Quartile errors and correlation
  intervals describe this sample and these checkpoints.
- **Why agreement can miss errors.** For the common norm, the triangle
  inequality implies `|E_CHGNet − E_MACE| ≤ D ≤ E_CHGNet + E_MACE`.
  Two large same-direction errors can yield low disagreement. A production
  screening threshold would need independently measured recall and calibration.
- **Performance.** Repeat processes on one allocation share node state,
  filesystem caches and GPU clock conditions. Timing order groups contain
  three trials each. Driver, architecture, cell size and chemistry can affect
  measurements beyond this workload.

## Future work

1. Compute converged DFT single points along the Si path, emphasizing the
   onset and peak of model disagreement. Compare force directions and
   projected pair forces as well as force magnitudes.
2. Evaluate structures screened against both training sets. Group related
   materials by chemistry or prototype, check warning-threshold recall, and
   quantify high-error cases missed at low disagreement.
3. Repeat alternated timing across independent, matched GPU allocations and
   measure GPU clocks, peak process memory, and host preprocessing separately.

## Contributions

Sreekara Dandibhotla established the original CHGNet workflow, selected the
research direction, supplied the Assignment 5 evidence, and provided
authorized ICE access. Codex assisted with Assignment 6 implementation,
execution, debugging, tests, analysis, and report preparation.

## References

- B. Deng et al., *CHGNet as a pretrained universal neural network potential
  for charge-informed atomistic modelling*, Nature Machine Intelligence 5,
  1031–1041 (2023). [Paper](https://doi.org/10.1038/s42256-023-00716-3) ·
  [Repository](https://github.com/CederGroupHub/chgnet)
- I. Batatia et al., *MACE: Higher order equivariant message passing neural
  networks for fast and accurate force fields*, NeurIPS 2022.
  [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4916725a79495066928869735a248981-Abstract-Conference.html)
- I. Batatia et al., *A foundation model for atomistic materials chemistry*.
  [Paper](https://arxiv.org/abs/2401.00096) ·
  [MACE-MP-0 release](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0)
- B. Deng, *Materials Project Trajectory (MPtrj) Dataset*, Figshare v2.
  [Dataset](https://doi.org/10.6084/m9.figshare.23713842.v2) ·
  [Versioned metadata](https://api.figshare.com/v2/articles/23713842/versions/2)
