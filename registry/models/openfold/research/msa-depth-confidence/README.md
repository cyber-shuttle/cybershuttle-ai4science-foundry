# OpenFold research: MSA depth and pLDDT as a stand-in for accuracy

Author: Akshit Kumar (`akshitk26`) · Base workflow: [PR #46, OpenFold reproducible inference](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/46)

## objective

The PR #46 recipe runs OpenFold v2.2.0 monomer inference on PACE ICE and was validated on one protein (6KWC chain A). This research asks:

1. **Generalization.** Does the same workflow, with no sequence databases on the cluster, give accurate structures for other 100 to 250 residue proteins, including a multi-domain one?
2. **Confidence as accuracy.** Does OpenFold's pLDDT track the real error (CA RMSD, TM-score, per-residue CA error) against the experimental structure? If it does, a user can trust pLDDT on proteins with no known structure.
3. **MSA depth.** How much MSA does OpenFold need? Each MSA is cut to 1, 16, 128 and 1024 sequences and compared with the full MSA and with no MSA.

## status

| experiment | job | status |
|---|---|---|
| baseline: example MSA, full ColabFold MSA, single sequence, 5 targets (11 predictions) | 7248505 | done, `results/run-7248505/` |
| per-residue pLDDT vs per-residue CA error on the baseline predictions | rescored from 7248505 | done, `results/run-7248505/per_residue.csv` and `summary.md` |
| MSA depth: 1, 16, 128, 1024 sequences, 5 targets (20 predictions) | not run yet | prepared: `subsample_msa.py` and `jobs/depth.sbatch` are written (subsampling checked locally, GPU step not run); first item in the handoff list |

Main baseline findings (details in `results/run-7248505/summary.md`):

- With a full MSA all five targets reach CA RMSD under 2 Å (0.52 to 1.91 Å, TM-score 0.87 to 0.99). The 6KWC anchor reproduces the validated run (pLDDT 96.67 vs 96.66, RMSD 1.152 vs 1.154 Å).
- Without an MSA every prediction has the wrong fold (RMSD 11.6 to 21.6 Å, TM-score 0.21 to 0.32) and pLDDT falls to 42 to 54.
- Mean pLDDT separates working from failed predictions (Pearson r = -0.97 over 11 predictions) but does not rank the good ones (r = -0.09 over the 6 MSA predictions).
- Per residue, pLDDT is well calibrated in bands: residues at pLDDT 90 or above have median CA error 0.51 Å and 93% are within 2 Å; residues under 50 have median error 17.7 Å. Within a good prediction it misses domain placement: the T4 lysozyme N-terminal lobe (residues 20 to 40) and the adenylate kinase LID (140 to 150) sit 3.5 to 4.8 Å off at pLDDT around 95.

## layout

| path | what it is |
|---|---|
| `targets.tsv` | the five targets and extra reference structures (4AKE for adenylate kinase) |
| `fetch_inputs.py` | downloads sequences and RCSB structures, gets MSAs from the ColabFold MMseqs2 server (standard library only) |
| `subsample_msa.py` | cuts each target's MSA to fixed depths (query kept first, random rows, fixed seed, deeper sets contain shallower ones) |
| `run_experiment.sh` | builds one alignment folder per condition and calls the PR #46 `scripts/run_inference.sh` unchanged |
| `summarize.py` | scores predictions: CA RMSD, TM-score, per-residue error, correlations, depth table, plot |
| `compare_ca_rmsd.py` | sequence alignment and Kabsch RMSD, copied from the PR #46 recipe so scoring runs without it |
| `jobs/baseline.sbatch`, `jobs/depth.sbatch` | Slurm jobs for PACE ICE |
| `inputs/` | committed FASTA, reference PDBs, gzipped MSAs, `MANIFEST.tsv`, `SHA256SUMS` |
| `results/run-<job id>/` | predictions (pLDDT in the B-factor column), `summary.md`, `summary.csv`, `per_residue.csv`, plot |
| `evidence/` | Slurm logs, platform record, GPU memory trace per job (7248352 is the failed first attempt) |

Primary implementation files: `run_experiment.sh`, `subsample_msa.py`, `summarize.py`. Results: `results/run-7248505/` and the depth run folder.

## dependencies

- The OpenFold recipe from PR #46 (`registry/models/biology/openfold/recipes/akshitk26-reproducible-inference` on branch `add-openfold-inference`), installed through its README steps 1 to 5: conda env, OpenFold v2.2.0 (`e938c18`), CUTLASS, weights `finetuning_no_templ_ptm_1.pt`. This folder reuses its `scripts/common.sh`, `scripts/run_inference.sh` and `.env`.
- PACE ICE: `gcc/12.3.0`, `cuda/12.1.1`, `anaconda3`, one NVIDIA GPU (validated on Quadro RTX 6000), 4 CPUs, 32 GB.
- Scoring alone (`summarize.py`, `subsample_msa.py`) needs only Python 3 and NumPy, so results can be re-scored on a laptop.

## data acquisition

ICE has no sequence databases and compute nodes have no internet. `fetch_inputs.py` runs once on a login node: it downloads each structure from `files.rcsb.org`, takes the query from SEQRES (6KWC uses the exact Assignment 2 FASTA), and gets an MSA from `https://api.colabfold.com` (mode `env`, at most 10,000 sequences per file). Everything it fetched on 2026-11-23 is committed under `inputs/` with checksums, so reruns do not depend on either server. Run it again only to add targets.

## how to run

On an ICE login node, with the PR #46 recipe installed:

```bash
export OPENFOLD_RECIPE=~/scratch/cybershuttle-ai4science-foundry/registry/models/biology/openfold/recipes/akshitk26-reproducible-inference
cd <this folder>
sbatch jobs/depth.sbatch        # MSA depth, about 15 minutes on an RTX 6000
sbatch jobs/baseline.sbatch     # repeats job 7248505
cat results/run-<job id>/summary.md
```

Other depths or seeds: `RESEARCH_CONDITIONS="d4 d64" MSA_SAMPLE_SEED=1 sbatch jobs/depth.sbatch`. To rescore a committed run without a GPU: `python summarize.py results/run-7248505`.

Check before trusting a new run: the `6KWC_A` example row must show 191/191 matched, pLDDT within 0.2 of 96.66 and CA RMSD within 0.05 Å of 1.154. In a depth run, the `d1` rows must equal the single-sequence rows of run 7248505, because the input is identical.

## limitations

- All five proteins were released before OpenFold's training cutoff, so the good scores may partly be memorization.
- ColabFold MSAs come from MMseqs2 on different databases than the jackhmmer/HHblits MSAs OpenFold was trained with, so the MSA effect mixes depth and search method.
- Five targets, one seed, one model (`model_3_ptm`), no templates, no relaxation. The mean-pLDDT correlation is a sign check: the r = -0.97 comes from two clusters, and the 6-point within-MSA value is not significant.
- Per-residue error uses one global superposition, so a domain that moves as a rigid body shows error on every residue in it. That is the right test for "is this residue placed correctly", but it penalizes pLDDT for inter-domain errors it is not designed to report (PAE is).
- Depth subsampling uses one random draw per depth. OpenFold samples at most 512 cluster rows by default and puts the rest in its extra-MSA stack, so the step from 128 to 1024 changes both stacks while the step above 1024 mostly changes the extra stack.

## handoff for future contributors

- Run the prepared MSA depth job (`sbatch jobs/depth.sbatch`, about 20 predictions) and commit `results/run-<job id>/`. The `d1` rows must match the single-sequence rows of run 7248505.
- Add targets released after OpenFold's training cutoff (CAMEO or recent PDB entries) to `targets.tsv`, run `fetch_inputs.py` on a login node, commit `inputs/`, and submit both jobs. This is the most important missing test.
- Run more subsampling seeds (`MSA_SAMPLE_SEED=1,2`) to put error bars on the depth curve, and try depths between 16 and 128 where the transition is expected.
- Write PAE out of the `_ptm` model (`--save_outputs` in `run_pretrained_openfold.py`) to test whether it catches the domain placement errors that pLDDT misses.
- If PR #46 is moved to the flat `registry/models/openfold/` layout, the default `OPENFOLD_RECIPE` path in `run_experiment.sh` already points at `../../recipes/akshitk26-reproducible-inference`.
