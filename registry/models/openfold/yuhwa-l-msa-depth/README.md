# OpenFold research: how much does accuracy depend on the MSA?

**Author:** Yuhwa Lee (`Yuhwa-L`), Fall 2026 VIP, CyberShuttle AI4Science Foundry
**Status:** proof of concept finished and analyzed (five proteins, four MSA depths, two GPU types). Not a production workflow.
**Builds on:** the OpenFold reproducible-inference recipe, `registry/models/openfold/yuhwa-l-reproducible-inference/` ([PR #41](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/41)). This folder adds no model code; it reuses that recipe's environment, alignments, reference structures, and measurement script.

## Question

OpenFold (an open-source PyTorch version of AlphaFold2) predicts a protein's 3D structure from its sequence plus two extra inputs:

- a **multiple sequence alignment (MSA)**: related sequences from other organisms, found by searching large databases, and
- **templates**: known structures of similar proteins.

The MSA search is the most expensive step of the workflow (2–6 hours per protein on 8 CPU cores on PACE, against 6–120 seconds of GPU time for the prediction). This experiment asks:

1. How much accuracy is lost as the MSA shrinks, down to the single input sequence, with everything else unchanged?
2. Does OpenFold's own confidence (pLDDT, pTM) notice the loss, so a cheap shallow-MSA run could be trusted or rejected automatically?
3. Are the results the same on a different GPU type?

## Method

| Step | File |
|---|---|
| Keep only the first N sequences of each MSA file (`bfd_uniref_hits.a3m`, `uniref90_hits.sto`, `mgnify_hits.sto`). The template search result (`hhsearch_output.hhr`) is copied unchanged, so only the MSA changes. N = 1 is the query alone. | `scripts/cut_msa.py` |
| For each protein and N in 1, 8, 32, 128: cut the alignments, then run the recipe's `measure_inference.py` with the baseline settings (`model_1_ptm`, seed 42, no relaxation, templates limited to structures released before the experimental one). One forward pass per setting. | `scripts/run_msa_depth.sh`, `slurm/msa_depth.slurm` |
| Join all runs with the full-MSA control; compare GPUs; measure alignment diversity (Neff); per-residue confidence against per-residue accuracy; simulate a confidence-gated workflow. CPU only. | `scripts/analyze_msa_depth.py` |
| Figures | `scripts/plot_msa_depth.py` |

The full-MSA control is the recipe's committed baseline (job 6886502, same A100 40GB card), copied to `baseline/measurements-6886502.csv`.

Proteins (all from the recipe; four were released in 2025, after OpenFold's training data): 9OUF_A (159 residues), 6KWC_1 (191), 9Q5U_A (325), 9NXH_A (500), 9LB7_A (777). The recipe's sixth protein, 8P5S_A (1,125), was left out to save GPU time.

Accuracy is measured against the experimental structure with the recipe's `structure_metrics.py`: TM-score (0–1; above 0.5 = correct fold), C-alpha lDDT (0–1, local accuracy), and C-alpha RMSD (Å).

## Reproduce

### 1. Get the recipe this builds on

Everything below needs the reproducible-inference recipe set up first: its Conda environment, OpenFold checkout, and unpacked alignments (its README sections 1 and 2.1). Once PR #41 is merged it sits next to this folder and nothing else is needed. Until then, clone the PR branch and point `RECIPE_DIR` at it:

```bash
git clone -b openfold-reproducible-inference https://github.com/Yuhwa-L/cybershuttle-ai4science-foundry.git ~/scratch/foundry-recipe
```

```bash
export RECIPE_DIR=~/scratch/foundry-recipe/registry/models/openfold/yuhwa-l-reproducible-inference
```

Then follow that recipe's README sections 1 and 2.1. No other downloads are needed: the alignments, reference structures, and model parameters (PACE shared copy) all come from the recipe.

### 2. Run the sweep (GPU, about 30 minutes on one A100)

From this folder:

```bash
sbatch slurm/msa_depth.slurm
```

Results go to `runs/a100-<job ID>/depth-<N>/<protein>/`; move the Slurm log `openfold-msa-depth-<job ID>.out` to `runs/a100-<job ID>/run.log`. Set `DEPTHS="1 4 16"` (for example) to try other depths. For an interactive allocation instead:

```bash
salloc --account=coc --partition=coc-gpu --gres=gpu:a100:1 --constraint=A100-40GB --cpus-per-task=8 --mem=64G --time=02:00:00
```

```bash
./scripts/run_msa_depth.sh 9OUF_A 6KWC_1 9Q5U_A 9NXH_A 9LB7_A
```

### 3. Analyze and plot (CPU, any node, about 5 minutes)

```bash
module load miniforge && conda activate openfold-env && python scripts/analyze_msa_depth.py
```

```bash
module load miniforge && python3 scripts/plot_msa_depth.py
```

`analyze_msa_depth.py` reads every folder in `runs/`. It treats `a100-7247623` as the primary run and `l40s-7247593` as the comparison; change `PRIMARY` and `SECONDARY` at the top of the script for new runs.

## Evidence of execution

| Run | GPU | Log | Results |
|---|---|---|---|
| Job 7247623, 2026-11-23 (primary) | NVIDIA A100-PCIE-40GB | `runs/a100-7247623/run.log` | `runs/a100-7247623/` |
| Job 7247593, 2026-11-22 | NVIDIA L40S 46 GB | `runs/l40s-7247593/run.log` | `runs/l40s-7247593/` |

All 40 runs (2 GPUs × 5 proteins × 4 depths) finished with status `ok`. Each protein folder has the predicted structure (`predictions/`), the prediction superposed on the experimental structure, per-residue confidence (`confidence.npz`: pLDDT and the PAE matrix), timings, and `result.json` with the exact OpenFold command. These runs were made with an earlier copy of the scripts that lived inside the recipe folder, so paths in the logs and `result.json` point to `yuhwa-l-reproducible-inference/msa-depth/`; the scripts here do the same thing from this folder.

Analysis outputs are in `analysis/`: `summary.md` / `summary.csv` (all numbers), `gpu_reproducibility.csv`, `msa_diversity.csv`, `templates.csv`, `residue_confidence.csv`, `residues.csv`, `gated_workflow.csv`, and `figures/`.

## Results (A100, job 7247623)

TM-score against the experimental structure (mean pLDDT in brackets). Full table with time, memory, pTM, lDDT, and RMSD: `analysis/summary.md`.

| Protein | Best template (coverage) | Depth 1 | Depth 8 | Depth 32 | Depth 128 | Full MSA |
|---|---|---|---|---|---|---|
| 9OUF_A (159) | 3GC6_A, 99.6% (77%) | 0.87 (78) | 0.93 (87) | 0.95 (90) | 0.95 (90) | 0.95 (88) |
| 6KWC_1 (191) | 2DFB_A, 100% (99%) | 0.99 (97) | 0.99 (97) | 0.99 (98) | 0.99 (97) | 0.99 (98) |
| 9Q5U_A (325) | 1V8H_A, 33.5% (14%): none | **0.32 (35)** | 0.75 (71) | 0.86 (86) | 0.93 (89) | 0.88 (92) |
| 9NXH_A (500) | 3AKH_A, 100% (64%, one domain) | 0.70 (71) | 0.70 (74) | 0.71 (91) | 0.72 (91) | 0.72 (92) |
| 9LB7_A (777) | 4KTP_A, 100% (94%) | 0.98 (92) | 0.99 (95) | 0.99 (96) | 0.99 (96) | 0.99 (96) |

![TM-score, pLDDT and pTM against MSA depth](analysis/figures/msa_depth.png)

Findings:

- **Templates decide how much the MSA matters.** With a near-full-length template (6KWC, 9LB7), the single sequence gives TM-score ≥ 0.98. Without one (9Q5U), the single sequence gives the wrong fold (0.32, RMSD 19.9 Å), and accuracy comes back as sequences are added: 0.75 at 8, 0.86 at 32, 0.93 at 128.
- **9Q5U also has the least diverse alignment.** Its full MSA has Neff 374 against 778–3,584 for the others (`analysis/msa_diversity.csv`, `figures/neff_vs_tm.png`), so it is the hardest case on both counts.
- **Partial templates need a modest MSA.** 9OUF reaches full accuracy at 32 sequences. 9NXH reaches full per-domain accuracy (lDDT 0.94) at 32, but its TM-score stays near 0.72 at every depth: the placement of its two domains is never recovered, even with the full MSA.
- **Confidence tracks accuracy, with one caveat.** Across 25 predictions, Spearman correlation of mean pLDDT with TM-score is 0.82; across 9,465 residues, per-residue pLDDT against per-residue lDDT is 0.77 (`figures/confidence_vs_accuracy.png`). But 9NXH at depth 32 has mean pLDDT 90.5 with TM-score 0.71: pLDDT is local, and only pTM (0.71) flags the domain-placement error.
- **A confidence-gated workflow loses little.** Rule: predict with 32 sequences per file; keep it if mean pLDDT ≥ 80 and pTM ≥ 0.75, otherwise run the full search. Four of five proteins are accepted from the shallow MSA, with a TM-score loss of at most 0.02 (`analysis/gated_workflow.csv`).
- **MSA depth does not change GPU time or memory.** OpenFold pads every input to 512 MSA rows in prediction mode, so peak memory is identical at depths 1–128 and time varies by less than 2% (except the job's first run, 9OUF at depth 1, which includes one-time setup). The savings from a shallow MSA are entirely in the CPU alignment search.
- **Same results on A100 and L40S.** Over the 20 paired runs, TM-score differs by at most 0.013, lDDT by 0.003, and mean pLDDT by 0.6 (`figures/gpu_reproducibility.png`). Most pairs are identical to three decimals. The L40S was 1.3–1.5 times slower.

## Known limitations

- Five proteins, and only one (9Q5U) without a usable template. The trends need a larger set before they can be generalized.
- One run per setting. OpenFold samples MSA rows at random (seed 42 here), so small differences, such as 9Q5U scoring higher at depth 128 (0.93) than with the full MSA (0.88), are not conclusive.
- Templates were never turned off, so their contribution is inferred from the template search output, not measured.
- "First N sequences" keeps the closest relatives. A real shallow search (for example one iteration, or a smaller database) would return a different set, and its CPU time was not measured; the alignment-time savings are estimated from the recipe's timings, not tested.
- Depth runs use one forward pass with no warm-up, so their times include first-pass setup; peak memory is not directly comparable with the baseline, which was measured after a warm-up pass.
- Neff for the full MSA is computed on at most 5,632 sequences (the most `model_1_ptm` reads in prediction mode), in the order uniref90, BFD, MGnify; OpenFold's own merge order may differ.

## Next steps for a future contributor

1. **Turn templates off** (`--max_template_date` before any hit, or remove `hhsearch_output.hhr`) and rerun the sweep, to measure the MSA effect alone.
2. **Compare with an MSA-free model.** ESMFold uses the ESM2 language model instead of an MSA (ESM2 is already in the Foundry). 9Q5U at depth 1 is the key test.
3. **Scale up**: the planned 40-protein set (CASP15/16 and post-2022 PDB chains, 100–1,200 residues), three seeds per setting, and more depths between 8 and 128.
4. **Measure a real shallow search** (for example jackhmmer with one iteration, or MMseqs2 as in ColabFold) and its CPU time, then test the gated workflow end to end.
5. **Smarter subsampling**: most diverse sequences instead of the top hits.

## Files

```
yuhwa-l-msa-depth/
├── README.md
├── scripts/
│   ├── cut_msa.py              keep the first N sequences of each MSA file
│   ├── run_msa_depth.sh        the sweep (calls the recipe's measure_inference.py)
│   ├── analyze_msa_depth.py    CPU analysis -> analysis/*.csv, summary.md
│   └── plot_msa_depth.py       analysis/figures/*.png
├── slurm/msa_depth.slurm       batch version of the sweep (A100 40GB)
├── baseline/measurements-6886502.csv   full-MSA control from the recipe
├── runs/a100-7247623/          primary sweep: logs, predictions, metrics
├── runs/l40s-7247593/          same sweep on an L40S
└── analysis/                   tables and figures
```
