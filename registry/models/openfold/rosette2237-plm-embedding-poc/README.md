# OpenFold without an MSA: plugging protein language models into OpenFold (proof of concept)

**Status:** exploratory proof of concept (not a validated recipe). It builds on the OpenFold inference recipe in
[../rosette2237-cameo-inference/](../rosette2237-cameo-inference/) (PR #44) and reuses its environment, weights,
CAMEO targets and scoring code. Tracking issue: [#11](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/issues/11).

OpenFold, like AlphaFold2, needs a multiple sequence alignment (MSA) of evolutionary relatives for every input
sequence. Building one takes minutes to hours of CPU time per protein against ~2.6 TB of sequence databases; the inference
recipe avoided that only because the CAMEO targets have precomputed alignments. For new sequences on a gateway such
as Cybershuttle, the MSA is the main obstacle. This PoC asks:

1. **How much accuracy does OpenFold lose when the MSA is replaced by a protein language model (PLM) embedding?**
   OpenFold ships *SoloSeq*, a variant trained on ESM-1b embeddings instead of MSAs. Both run on the same CAMEO chains.
2. **How many MSA sequences is the embedding worth?** OpenFold is run with MSAs subsampled to 1…256 sequences; the
   PLM arm is placed on that curve.
3. **Can a newer PLM be plugged in without retraining OpenFold?** ESM-2 (a separate foundry model,
   [registry/models/esm2](../../esm2/)) has a different embedding space. A zero-shot swap is compared with a linear
   adapter (ridge regression ESM-2 → ESM-1b) fitted on 2,000 unrelated PDB chains.

## Design

Every arm uses the recipe's settings: OpenFold v2.2.0, `--data_random_seed 42`, no relaxation, template cutoff
2021-10-10, one H100/H200 per array task. Targets are the recipe's CAMEO window chains (≤700 residues):
`msa109` (109 chains with OpenProteinSet MSAs) and `post72` (72 chains released after OpenProteinSet's snapshot,
which the recipe had to exclude because they have no MSA).

| Task | Arm | Model and input | Targets |
|---|---|---|---|
| 0–8 | `msa_n1` … `msa_n256` | OpenFold `finetuning_no_templ_ptm_1` (`model_3_ptm`), MSA subsampled to N sequences (query + N−1, seeded, nested) | msa109 |
| 9 | `msa_full_rewrite` | same model, the full MSA re-written by this PoC's code (control: must equal the recipe's run) | msa109 |
| 10 | `soloseq_esm1b` | OpenFold SoloSeq `seq_model_esm1b_ptm`, ESM-1b embedding, no templates | all 181 |
| 11 | `soloseq_esm1b_templates` | SoloSeq, ESM-1b embedding + the recipe's PDB70 template hits | msa109 |
| 12 | `soloseq_esm2_650m_raw` | SoloSeq, raw ESM-2 650M embedding (same width, 1280; zero-shot swap) | all 181 |
| 13–16 | `soloseq_esm2_{650m,3b,150m,35m}_adapter` | SoloSeq, ESM-2 embedding mapped into ESM-1b space by a ridge adapter | all 181 |
| 17 | `soloseq_zeros` | SoloSeq, all-zero embedding (control: what SoloSeq does with no PLM information) | all 181 |
| 18 | `soloseq_esm2_650m_mlp_adapter` | SoloSeq, ESM-2 650M through a nonlinear adapter (ridge + MLP residual; follow-up) | all 181 |
| — | `msa_full`, `msa_full_templates` | the recipe's canonical runs (full MSA, without / with templates), scored as reference arms | msa109 |

**Leakage check.** SoloSeq's published ESM-1b training embeddings (`s3://openfold/soloseq_embeddings/`) contain
PDB chains released up to **2021-08-18** and none of the 181 test chains, so every test chain is held out from
SoloSeq's PDB training data. The adapter is fitted only on PDB chains released on or before that date, none
identical to a test chain, and the test chains are never used to fit it.

## Reproduce

**Prerequisites.** Run the inference recipe's setup first (conda env, OpenFold build, weights, CAMEO inputs); see
[../rosette2237-cameo-inference/README.md](../rosette2237-cameo-inference/README.md). The PoC adds ~27 GB under
`$POC_ROOT` (default `$OF_ROOT/plm-poc`, i.e. `~/scratch/openfold-repro/plm-poc`) and never modifies the recipe's
environment, inputs or runs.

```bash
cd registry/models/openfold/rosette2237-plm-embedding-poc   # every script runs from here
setup=$(sbatch --parsable scripts/setup_poc.sh)                                          # CPU, ~3 min
msa=$(sbatch --parsable --dependency=afterok:$setup --array=0-9 scripts/run_arm.sh)      # GPU, 10 tasks, 15–25 min each
emb=$(sbatch --parsable --dependency=afterok:$setup scripts/embed_and_fit.sh)            # GPU, ~13 min
solo=$(sbatch --parsable --dependency=afterok:$emb --array=10-17 scripts/run_arm.sh)     # GPU, 8 tasks, ~10 min each
mlp=$(sbatch --parsable --dependency=afterok:$emb scripts/fit_mlp_adapter.sh)            # GPU, ~1 min (follow-up)
t18=$(sbatch --parsable --dependency=afterok:$mlp --array=18 scripts/run_arm.sh)         # GPU, ~10 min
sbatch --dependency=afterok:$msa scripts/check_rng_order.sh                              # GPU, ~4 min (reproducibility check)
sbatch --dependency=afterany:$msa:$solo:$t18 scripts/score_and_analyze.sh                # CPU, ~3 min
source scripts/config.sh && activate_env && python scripts/check_soloseq_leakage.py     # login node, ~30 s
```

| Step | Script | What it does |
|---|---|---|
| Setup | [scripts/setup_poc.sh](scripts/setup_poc.sh) | Installs `fair-esm` and `matplotlib` from hash-pinned wheels ([requirements-poc.txt](requirements-poc.txt)) into `$POC_ROOT/pylib` (the recipe's env is untouched); downloads the SoloSeq and ESM weights and checks them against [results/weights.sha256](results/weights.sha256); runs [scripts/prepare_inputs.py](scripts/prepare_inputs.py) |
| Inputs | [scripts/prepare_inputs.py](scripts/prepare_inputs.py) | FASTA for 181 chains; MSA depth series; template dirs; adapter training set; [results/poc_manifest.tsv](results/poc_manifest.tsv) |
| Embeddings | [scripts/embed.py](scripts/embed.py) | ESM-1b and ESM-2 35M/150M/650M/3B final-layer embeddings; checks ours against OpenFold's published SoloSeq training embeddings |
| Adapter | [scripts/fit_adapter.py](scripts/fit_adapter.py) | Ridge maps ESM-2 → ESM-1b, fidelity metrics, SoloSeq input files for every arm |
| MSA depth | [scripts/msa_stats.py](scripts/msa_stats.py) | N_seq and N_eff (80% identity) of each full MSA |
| Inference | [scripts/run_arm.sh](scripts/run_arm.sh) | One OpenFold arm per array task (table above) |
| Scoring | [scripts/score.py](scripts/score.py) | lDDT-Cα, GDT-TS, Cα-RMSD with the recipe's own `evaluate.ca_metrics` |
| Analysis | [scripts/analyze.py](scripts/analyze.py) | Summary statistics, paired bootstrap CIs, MSA-equivalent depth, figures |
| Follow-up adapter | [scripts/fit_mlp_adapter.py](scripts/fit_mlp_adapter.py) | Ridge + MLP residual adapter for ESM-2 650M (task 18 uses it) |
| Diagnostics | [scripts/adapter_diagnostics.py](scripts/adapter_diagnostics.py) | Adapter fidelity in raw ESM-1b space and through SoloSeq's own input projection |
| Leakage check | [scripts/check_soloseq_leakage.py](scripts/check_soloseq_leakage.py) | Lists SoloSeq's training embeddings; checks every test chain ([results/soloseq_leakage_check.json](results/soloseq_leakage_check.json)) |
| RNG check | [scripts/check_rng_order.sh](scripts/check_rng_order.sh) | Reruns 3 targets alone to test whether predictions depend on the rest of the batch |

[scripts/config.sh](scripts/config.sh) sources the recipe's `config.sh` and adds the PoC paths. To run one arm
again: `sbatch --array=13 scripts/run_arm.sh`. Each GPU job asks for 1 CPU, because ICE's GPU nodes often have a free
GPU but only one or two free cores. A few GPUs run about 3× slower than the rest, so `run_arm.sh` allows 75 minutes per
arm although most finish in 10–25.

### Where results are written

| What | Path |
|---|---|
| Predictions (pLDDT in the B-factor column), GPU time per target | `$POC_RUNS/<arm>/predictions/`, `$POC_RUNS/<arm>/timings.json` |
| Embeddings in OpenFold's SoloSeq format | `$POC_DATA/emb/<arm>/<tag>/<tag>.pt` |
| Subsampled MSAs | `$POC_DATA/msa_depth/n<N>/<tag>/msa.a3m` |
| Per-prediction scores and file hashes | [results/metrics.csv](results/metrics.csv) |
| Summary statistics | [results/summary.json](results/summary.json) |
| Adapter fidelity, embedding check, timings | [results/adapter_metrics.json](results/adapter_metrics.json), [results/embedding_check.json](results/embedding_check.json), [results/embedding_timings.json](results/embedding_timings.json) |
| MSA depth per target | [results/msa_stats.tsv](results/msa_stats.tsv) |
| Figures | [results/figures/](results/figures/) |
| Slurm logs | [results/logs/](results/logs/) |

## Results

All runs: 2026-11-24/25 on ICE (OpenFold arms on H100/H200, embeddings on a V100-16GB), 2,865 predictions, 0 missing.
Numbers are mean lDDT-Cα with 95% bootstrap CIs over targets, from [results/summary.json](results/summary.json).

| Arm | 109 MSA chains | 72 post-snapshot chains | Paired vs full MSA (109) |
|---|---|---|---|
| OpenFold, MSA N = 1 / 4 / 16 / 32 | 0.309 / 0.516 / 0.777 / 0.834 | — | −0.600 / −0.393 / −0.132 / −0.075 |
| OpenFold, MSA N = 64 / 128 / 256 | 0.859 / 0.880 / 0.890 | — | −0.050 / −0.029 / −0.020 |
| OpenFold, full MSA (PR #44; median 10,869 seqs) | **0.909** [0.891, 0.925] | — | — |
| SoloSeq + ESM-1b (no MSA) | **0.817** [0.792, 0.840] | 0.763 | −0.093 [−0.115, −0.072] |
| SoloSeq + ESM-1b + templates | 0.858 | — | −0.051 [−0.069, −0.035] |
| SoloSeq + ESM-2 35M / 150M, ridge adapter | 0.654 / 0.768 | 0.650 / 0.730 | −0.256 / −0.142 |
| SoloSeq + ESM-2 650M, ridge adapter | **0.826** [0.803, 0.848] | 0.787 | −0.083 [−0.102, −0.065] |
| SoloSeq + ESM-2 3B, ridge adapter | **0.830** [0.806, 0.853] | 0.801 | −0.079 [−0.099, −0.060] |
| SoloSeq + ESM-2 650M, MLP adapter | 0.820 | 0.778 | −0.090 |
| SoloSeq + raw ESM-2 650M (no adapter) | 0.266 | 0.277 | −0.643 |
| SoloSeq + zero embedding | 0.262 | 0.271 | −0.648 |

![MSA depth curve](results/figures/msa_depth_curve.png)

- **Exchange rate.** An ESM-1b embedding is worth about **26 MSA sequences** (95% CI 21–31); ESM-2 3B through the
  adapter about 31. A full MSA is still clearly better (+0.09 lDDT-Cα).
- **No orphan advantage.** The MSA-vs-PLM gap does not depend on MSA depth (Spearman ρ = −0.15, p = 0.11); SoloSeq's own
  accuracy rises with N_eff (ρ = 0.45), so the language model carries the same evolutionary information as the MSA.
  ![Per-target accuracy vs N_eff](results/figures/per_target_neff.png)
- **Cross-model interface.** Raw ESM-2 is useless to SoloSeq (same width, different space: cosine to ESM-1b −0.01;
  accuracy equal to a zero embedding). A ridge adapter fitted on 2,000 unrelated chains in seconds makes ESM-2 a drop-in
  replacement: on all 181 chains ESM-2 650M beats native ESM-1b by +0.016 [+0.004, +0.028] and ESM-2 3B by +0.023
  [+0.013, +0.035], without retraining OpenFold.
  ![Adapter fidelity and accuracy](results/figures/adapter_scaling.png)
- **Fidelity is not the goal.** The ridge adapters reproduce only 24–34% of ESM-1b's variance (43–55% inside the 512
  directions SoloSeq's input layer reads). The MLP adapter reproduces more (R² 0.36) but is significantly *worse* for structure
  than the ridge map (−0.008 [−0.013, −0.003]); see [results/adapter_diagnostics.json](results/adapter_diagnostics.json).
- **Triage.** SoloSeq's pLDDT tracks its accuracy (Pearson r = 0.91). Building an MSA only for targets with SoloSeq
  pLDDT < 85 (55% of them) costs −0.015 lDDT-Cα on average; < 80 (32%) costs −0.032.
- **Controls.** The full-MSA rewrite reproduces PR #44's predictions byte for byte (109/109); our ESM-1b embeddings
  equal OpenFold's published SoloSeq training embeddings to 1e-5; no test chain is in SoloSeq's training set.
- **Reproducibility caveat.** OpenFold v2.2.0 draws MSA sampling from one global RNG stream per run, so a prediction
  depends on the other targets in the same run: rerun alone, `7bcj_A` changes from 0.584 to 0.558
  ([results/rng_order_check.json](results/rng_order_check.json)).
- **Cost.** ESM-1b embedding: 58 ms per chain (V100); SoloSeq inference: median 1.7 s per target vs about 5 s for the
  MSA model on the same GPUs, and no 2.6 TB database or MSA search.

## Limitations

- One seed (42) per arm and one random subsample per depth; CIs cover target sampling only. Rerunning a hard target
  alone moved its lDDT-Cα by 0.026, so differences below ~0.01 between arms should not be over-read.
- The 72 post-snapshot chains have no MSA baseline (no precomputed alignments); only SoloSeq arms cover them.
- OpenFold's MSA weights may have seen the 109 MSA chains in training (PR #44 found no sign of inflation); SoloSeq's
  PDB training data ends 2021-08-18 and contains none of the 181 chains.
- The adapter training set excludes identical sequences but not homologs; validation R² is therefore optimistic
  (MLP: 0.43 on held-out PDB chains vs 0.36 on the test chains). The adapter is per-residue and never sees structures.
- The triage thresholds are evaluated on the same 109 chains they would be tuned on.
- Monomers ≤ 700 residues, no relaxation, Cα metrics only. GPU timings vary by device: two tasks ran on GPUs about 3×
  slower than the rest (as in PR #44), so medians are reported.

## Licenses

OpenFold code Apache-2.0; OpenFold and SoloSeq weights, OpenProteinSet and SoloSeq embeddings CC BY 4.0; ESM-1b and
ESM-2 weights and `fair-esm` MIT; PDB data CC0 1.0. Cite Ahdritz *et al.*, *Nature Methods* 21, 1514–1524 (2024);
Rives *et al.*, *PNAS* 118, e2016239118 (2021) (ESM-1b); Lin *et al.*, *Science* 379, 1123–1130 (2023) (ESM-2).
