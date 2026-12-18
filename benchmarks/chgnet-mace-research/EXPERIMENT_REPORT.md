# Assignment 5 · Running CHGNet and MACE-MP on the same structures

I added MACE-MP to my CHGNet inference setup on PACE ICE. I wanted to check that both models agreed with numerical force and stress derivatives, then compare their DFT errors, inference times, and response to displaced silicon. [Original CHGNet PR](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/50) · [Re-run the baseline](README.md#re-run-the-assignment-5-baseline)

## Setup

| Item | Version or input |
|---|---|
| CHGNet | `chgnet==0.4.2`, checkpoint 0.3.0 |
| MACE-MP | `mace-torch==0.3.12`, MACE-MP-0 medium, `2023-12-03-mace-128-L1_epoch-199.model` |
| Runtime | Python 3.11, PyTorch 2.5.1, CUDA build 12.4, ASE 3.26.0, pymatgen 2025.1.9 |
| Benchmark | MPtrj v2, 24 frames from 24 materials, seed 42 |
| Hardware | Quadro RTX 6000, four CPU threads, 16 GiB host memory, driver 580.178.04 |

Both models read the same periodic structure. The MACE adapter checks that converting to ASE preserves the atom order, coordinates, and cell. I used the standard e3nn path and cast the MACE weights to float32. The adapters report energy in eV and eV/atom, forces in eV/Å, and tension-positive stress in GPa. I converted MPtrj stress from compression-positive kbar by multiplying by −0.1. CHGNet's energy MAE uses the MP2020-corrected labels. MACE predicts raw VASP energies and has no absolute energy MAE in this table. [CHGNet checkpoint](https://github.com/CederGroupHub/chgnet/tree/main/chgnet/pretrained/0.3.0) · [MACE checkpoint and energy convention](https://github.com/ACEsuit/mace#pretrained-foundation-models) · [MPtrj v2](https://doi.org/10.6084/m9.figshare.23713842.v2)

## Smoke checks

Both models evaluated all seven configurations and passed five checks. A rigid translation preserved the energy within the check tolerance, and net force norms were below 7 × 10⁻⁸ eV/Å. I used a ±0.005 Å displacement for the force derivative and evaluated stress around a 2% expansion of the cell. The analytic and finite-difference stresses were both positive.

| Check | CHGNet analytic / finite difference | MACE-MP analytic / finite difference |
|---|---:|---:|
| Force on atom 0 along x (eV/Å) | −0.308168 / −0.307083 | −0.236856 / −0.236893 |
| Mean normal stress (GPa) | 2.412481 / 2.411883 | 2.985303 / 2.985500 |

## MPtrj benchmark

I ran both models sequentially in separate processes on the same GPU. Each model warmed up on three frames and made three synchronized energy, force, and stress calls per frame. The benchmark uses the median call time for each frame. MACE's ASE cache was cleared between calls. Initialization covers backend import and model loading after CUDA context setup. Peak allocation is PyTorch memory after warmup.

| Model | Frames completed | Force MAE (meV/Å) | Stress MAE (GPa) | Energy MAE (meV/atom) | Init (s) | Median / P90 (ms) | Peak allocated (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CHGNet | 24/24 | 49.162 | 0.205 | 23.818 | 1.726 | 41.063 / 50.224 | 585.182 |
| MACE-MP | 24/24 | 48.791 | 0.265 | — | 3.577 | 30.302 / 33.213 | 322.901 |

The force MAEs differ by 0.37 meV/Å over 1,719 pooled Cartesian force components. MACE took about twice as long to initialize, then had 26% lower median latency and 45% lower peak PyTorch allocation on this GPU. These checkpoint families trained on MPtrj, so this 24-frame comparison can include training data. From the earlier CHGNet-only A40 run, the magnetic moment MAE was 0.031503 μB. [Comparison JSON](results/assignment-5/unified-7389684/comparison.json) · [Original A40 results](https://github.com/SreeDan/chgnet-ice-repro/blob/3d4f1e1826cbb07277418da84742e1abdb1f6d1b/docs/run_report.md)

## Displaced silicon

I used an eight-atom diamond Si cell with a 5.43 Å lattice constant. For each seed from 42 through 46, I sampled Gaussian displacements, subtracted the mean displacement, and scaled to RMS distances of 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, and 0.30 Å. Including the pristine cell gave 36 inputs. The table averages across seeds. For each model, relative energy uses that model's pristine energy as zero.

| RMS displacement (Å) | CHGNet ΔE (meV/atom) | MACE-MP ΔE (meV/atom) | CHGNet mean force (eV/Å) | MACE-MP mean force (eV/Å) | Mean force disagreement (eV/Å) |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 40.29 | 41.84 | 0.837 | 0.978 | 0.157 |
| 0.20 | 162.17 | 177.45 | 2.219 | 2.256 | 0.195 |
| 0.30 | 426.26 | 410.20 | 4.844 | 3.727 | 1.230 |

Both models completed all 36 inputs. At 0.30 Å, disagreement ranged from 0.340 to 2.122 eV/Å across seeds. Seed 45 gave both the largest disagreement and the shortest bond, 1.879 Å versus 2.351 Å in the pristine cell. That observation led me to the controlled bond sweep. The displacement series has no DFT labels. [Per-seed CSV](results/assignment-5/unified-7389684/perturbation.csv) · [Silicon figure](results/assignment-5/unified-7389684/silicon_response.pdf) · [Follow-up results](RESEARCH_FINDINGS.md)

## ICE jobs

The MACE setup job `7389649` finished in 3m 37s. GPU job `7389684` finished in 1m 49s on November 27, 2026. Both exited with code `0:0`, and all 13 local tests passed. The archive has the checkpoint hashes, input hashes, package versions, predictions, and warnings from loading the models. [Slurm accounting](results/assignment-5/unified-7389684/slurm_accounting.txt) · [Artifact checksums](results/assignment-5/unified-7389684/artifact_checksums.sha256) · [Run archive](evidence/ice-runs.zip)
