# OpenFold without an MSA: plugging protein language models into OpenFold

**Status: completed research proof of concept, finalized and re-verified (2026-12-09).** All 19 experiment arms have
run (2,865 predictions, 0 missing), are scored with the inference recipe's own metric code, and the finalized code
reproduces the original outputs (see [Verification](#verification)). It is research code, not a validated production
recipe.

- **Builds on:** the OpenFold CAMEO inference recipe in [../rosette2237-cameo-inference/](../rosette2237-cameo-inference/)
  (PR #44). This PoC reuses its conda environment, OpenFold build, MSA-model weights, staged CAMEO inputs and scoring
  code, so it needs that directory next to it (the research PR is stacked on PR #44).
- **Tracking issue:** [#11](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/issues/11).
- **Foundry metadata:** [recipes/openfold-plm-embedding-poc.yaml](recipes/openfold-plm-embedding-poc.yaml),
  [benchmarks/openfold-plm-poc-ice.yaml](benchmarks/openfold-plm-poc-ice.yaml).

## Contents

[Research question](#research-question) · [Results](#results) · [Repository layout](#repository-layout) ·
[Pipeline](#pipeline) · [Requirements](#requirements) · [Data](#data-acquisition) · [Reproduce](#reproduce) ·
[Verification](#verification) · [Compute cost](#compute-cost) · [Implementation notes](#implementation-notes) ·
[Troubleshooting](#troubleshooting) · [Limitations](#known-limitations) · [Continuing the work](#continuing-the-work) ·
[Changes since the PoC](#changes-in-the-finalization) · [Licenses](#licenses-and-citations)

## Research question

OpenFold, like AlphaFold2, needs a multiple sequence alignment (MSA) of evolutionary relatives for every input. Building
one takes minutes to hours of CPU time per protein against ~2.6 TB of sequence databases; the inference recipe avoided
that only because the CAMEO targets have precomputed alignments, and had to exclude the 72 window chains without one.
OpenFold ships **SoloSeq**, a variant trained to read an ESM-1b embedding instead of an MSA. This PoC asks:

1. **Cost of dropping the MSA.** How much accuracy does OpenFold lose when the MSA is replaced by an ESM-1b embedding,
   on the same chains, settings and metric as the inference recipe?
2. **Exchange rate.** How many MSA sequences is the embedding worth? (OpenFold is run with MSAs subsampled to 1…256.)
3. **Failure modes.** Does the gap depend on MSA depth (N_eff)? Does SoloSeq's pLDDT flag its failures?
4. **Cross-model interface.** Can ESM-2 (a separate foundry model, [registry/models/esm2](../../esm2/)) be plugged into
   SoloSeq without retraining OpenFold, through an adapter into ESM-1b space?

Hypotheses fixed before running: **H1** SoloSeq is clearly below full-MSA OpenFold but far above single-sequence
OpenFold; **H2** ESM-1b is worth a shallow MSA (tens of sequences); **H3** the MSA advantage shrinks for MSA-poor chains;
**H4** raw ESM-2 fails as a drop-in, an adapter recovers part of the accuracy, more for larger ESM-2.

### Experiment arms

Defined once in [config/arms.tsv](config/arms.tsv) and read by `run_arm.sh`, `score.py`, `analyze.py` and the tests.
Every arm uses the recipe's settings: OpenFold v2.2.0, `--data_random_seed 42`, no relaxation, template cutoff
2021-10-10, one H100/H200 per array task.

| Task | Arm | Model and input | Chains |
|---|---|---|---|
| 0–8 | `msa_n1` … `msa_n256` | OpenFold `finetuning_no_templ_ptm_1` (`model_3_ptm`), MSA subsampled to N sequences (query + N−1, seeded, nested) | msa109 |
| 9 | `msa_full_rewrite` | Same model, full MSA rewritten by this PoC (control: must equal the recipe's run byte for byte) | msa109 |
| 10 | `soloseq_esm1b` | SoloSeq `seq_model_esm1b_ptm`, ESM-1b embedding, no templates | all181 |
| 11 | `soloseq_esm1b_templates` | SoloSeq, ESM-1b + the recipe's PDB70 template hits | msa109 |
| 12 | `soloseq_esm2_650m_raw` | SoloSeq, raw ESM-2 650M (same width, 1,280; zero-shot swap; control) | all181 |
| 13 / 14 / 15 / 16 | `soloseq_esm2_{650m,3b,150m,35m}_adapter` | SoloSeq, ESM-2 mapped into ESM-1b space by a ridge adapter | all181 |
| 17 | `soloseq_zeros` | SoloSeq, all-zero embedding (control: no PLM information) | all181 |
| 18 | `soloseq_esm2_650m_mlp_adapter` | SoloSeq, ESM-2 650M through a ridge + MLP adapter (follow-up) | all181 |
| — | `msa_full`, `msa_full_templates` | The recipe's canonical runs (full MSA without / with templates), scored as references | msa109 |

`msa109` = the 109 CAMEO window chains with OpenProteinSet MSAs; `post72` = the 72 released after OpenProteinSet's
snapshot (no MSA, excluded from the inference recipe); `all181` = both.

## Results

Runs: 2026-11-24/25 on ICE (OpenFold arms on H100/H200, embeddings on a V100). Mean lDDT-Cα with 95% bootstrap CIs over
chains, from [results/summary.json](results/summary.json); per-prediction scores in [results/metrics.csv](results/metrics.csv).

| Arm | 109 MSA chains | 72 post-snapshot chains | Paired vs full MSA (109) |
|---|---|---|---|
| OpenFold, MSA N = 1 / 4 / 16 / 32 | 0.309 / 0.516 / 0.777 / 0.834 | — | −0.600 / −0.393 / −0.132 / −0.075 |
| OpenFold, MSA N = 64 / 128 / 256 | 0.859 / 0.880 / 0.890 | — | −0.050 / −0.029 / −0.020 |
| OpenFold, full MSA (recipe; median 10,869 sequences) | **0.909** [0.891, 0.925] | — | — |
| SoloSeq + ESM-1b (no MSA) | **0.817** [0.792, 0.840] | 0.763 [0.719, 0.805] | −0.093 [−0.115, −0.071] |
| SoloSeq + ESM-1b + templates | 0.858 [0.834, 0.880] | — | −0.051 [−0.069, −0.035] |
| SoloSeq + ESM-2 35M / 150M, ridge adapter | 0.654 / 0.768 | 0.650 / 0.730 | −0.256 / −0.142 |
| SoloSeq + ESM-2 650M, ridge adapter | **0.826** [0.803, 0.848] | 0.787 [0.744, 0.826] | −0.083 [−0.102, −0.064] |
| SoloSeq + ESM-2 3B, ridge adapter | **0.830** [0.806, 0.853] | 0.801 [0.759, 0.838] | −0.079 [−0.099, −0.060] |
| SoloSeq + ESM-2 650M, MLP adapter | 0.820 [0.796, 0.842] | 0.778 [0.735, 0.818] | −0.090 [−0.110, −0.070] |
| SoloSeq + raw ESM-2 650M (no adapter) | 0.266 | 0.277 | −0.643 |
| SoloSeq + zero embedding | 0.262 | 0.271 | −0.648 |

![MSA depth curve](results/figures/msa_depth_curve.png)

- **H1 holds.** Single-sequence OpenFold collapses (0.309); SoloSeq keeps 90% of full-MSA accuracy (0.817 vs 0.909) but
  is at least as good as the full MSA on only 10 of 109 chains.
- **H2 holds.** ESM-1b is worth **26 MSA sequences** (95% CI 21–31); ESM-2 650M / 3B through the ridge adapter 29 / 31.
- **H3 is not supported.** The MSA-minus-SoloSeq gap does not depend on MSA depth (Spearman ρ = −0.15, p = 0.11);
  SoloSeq's own accuracy rises with N_eff (ρ = 0.45), like OpenFold's (ρ = 0.37).
  ![Per-target accuracy vs N_eff](results/figures/per_target_neff.png)
- **H4 holds.** Raw ESM-2 is useless to SoloSeq (same width, different space: cosine to ESM-1b −0.01; accuracy equal to
  a zero embedding). A ridge map fitted on 2,000 unrelated PDB chains makes it a drop-in replacement: on all 181 chains
  ESM-2 650M beats native ESM-1b by +0.016 [+0.004, +0.028] and ESM-2 3B by +0.023 [+0.013, +0.035], without
  retraining OpenFold.
  ![Adapter fidelity and accuracy](results/figures/adapter_scaling.png)
- **Fidelity is not the goal.** The ridge adapters reproduce 24–34% of ESM-1b's variance (43–55% inside the 512
  directions SoloSeq's input layer reads). The MLP adapter reproduces more (R² 0.36) but is significantly *worse* for
  structure than the ridge map: −0.008 [−0.013, −0.003] ([results/adapter_diagnostics.json](results/adapter_diagnostics.json)).
- **Triage.** SoloSeq's pLDDT tracks its accuracy (Pearson r = 0.91 on 109 chains, 0.94 on the 72). Building an MSA only
  when SoloSeq pLDDT < 85 (55% of chains) gives 0.895 (all-MSA: 0.909); < 80 (32%) gives 0.878.
- **Controls.** The full-MSA rewrite reproduces the recipe's 109 predictions byte for byte; our ESM-1b embeddings equal
  OpenFold's published SoloSeq training embeddings to 9.5 × 10⁻⁶; none of the 181 chains is in SoloSeq's training set
  (which ends 2021-08-18).
- **Reproducibility caveat in OpenFold.** OpenFold v2.2.0 draws MSA sampling from one global RNG stream per run, so a
  prediction depends on the other chains in the run: rerun alone, `7bcj_A` changes from 0.584 to 0.558
  ([results/rng_order_check.json](results/rng_order_check.json)).
- **Cost.** ESM-1b embedding 58 ms per chain (V100); SoloSeq inference median 1.7 s per chain vs 4.9–5.6 s for the
  MSA model (per-arm medians on normal-speed H100/H200 GPUs), and no 2.6 TB database or MSA search
  ([results/benchmark.json](results/benchmark.json)).

## Repository layout

```text
rosette2237-plm-embedding-poc/
├── README.md                      this file
├── requirements-poc.txt           extra packages (fair-esm, matplotlib + deps), hash-pinned wheels
├── config/arms.tsv                experiment arms: task id, arm, model, chain set, input directory (single source of truth)
├── recipes/                       foundry execution recipe (YAML)
├── benchmarks/                    foundry benchmark record (YAML)
├── scripts/
│   ├── config.sh                  environment: sources the inference recipe's config.sh, PoC paths, helpers
│   ├── run_pipeline.sh            submits the whole study as dependent Slurm jobs (--dry-run to preview)
│   │   ── Slurm jobs ──
│   ├── setup_poc.sh               CPU: packages, checksummed weights, prepare_inputs.py
│   ├── embed_and_fit.sh           GPU: embed.py, fit_adapter.py, msa_stats.py
│   ├── run_arm.sh                 GPU array: one OpenFold arm per task (reads config/arms.tsv)
│   ├── fit_mlp_adapter.sh         GPU: follow-up MLP adapter
│   ├── check_rng_order.sh         GPU: run-order reproducibility check
│   ├── score_and_analyze.sh       CPU: score.py, adapter_diagnostics.py, analyze.py, verify_results.py
│   │   ── pipeline steps ──
│   ├── prepare_inputs.py          test FASTA, MSA depth series, template dirs, pinned adapter training set, manifest
│   ├── embed.py                   ESM-1b / ESM-2 per-residue embeddings; check against OpenFold's embeddings
│   ├── fit_adapter.py             ridge adapters ESM-2 → ESM-1b; SoloSeq input files for every arm
│   ├── fit_mlp_adapter.py         ridge + MLP residual adapter (ESM-2 650M)
│   ├── msa_stats.py               N_seq and N_eff of each MSA
│   │   ── evaluation ──
│   ├── score.py                   lDDT-Cα, GDT-TS, Cα-RMSD with the recipe's evaluate.ca_metrics
│   ├── analyze.py                 statistics (bootstrap CIs, paired differences, MSA-equivalent depth, triage)
│   ├── figures.py                 the three figures
│   ├── adapter_diagnostics.py     adapter fidelity in raw space and through SoloSeq's input projection
│   ├── check_soloseq_leakage.py   is any test chain in SoloSeq's training set? (network, login node)
│   ├── compare_rng_order.py       second half of check_rng_order.sh
│   │   ── shared library ──
│   ├── poc_common.py              paths, TSV/JSON I/O, checksums, arm registry, chain groups (no dependencies)
│   ├── poc_adapters.py            SoloSeq embedding file format, train/validation split, ridge, fidelity (torch)
│   │   ── verification and benchmarking ──
│   ├── verify_results.py          consistency of results/ (+ --data: checksums of the files in scratch)
│   ├── verify_cpu.sh, verify_gpu.sh   re-run steps into $POC_ROOT/verify with the current code
│   ├── compare_outputs.py         compare those re-runs with the original outputs
│   ├── collect_job_accounting.sh  sacct → results/job_accounting.tsv
│   └── benchmark_summary.py       results/benchmark.json (GPU-hours, seconds per chain, queue waits)
├── tests/                         unit tests (unittest; CPU only, synthetic data) + integration test of results/
└── results/                       committed outputs, logs and evidence; index in results/README.md
```

Large files never enter git. They live under `$POC_ROOT` (default `$OF_ROOT/plm-poc` =
`~/scratch/openfold-repro/plm-poc`, ~27 GB):

| Path | Content |
|---|---|
| `$POC_ROOT/pylib/` | `fair-esm`, `matplotlib` and dependencies (pip `--target`; the recipe's env is untouched) |
| `$POC_ROOT/weights/` | SoloSeq checkpoint and ESM checkpoints (17 GB) |
| `$POC_DATA/fasta/{all181,msa109,post72}/` | One FASTA per test chain |
| `$POC_DATA/msa_depth/{n1,…,n256,full}/<tag>/msa.a3m` | Subsampled MSAs |
| `$POC_DATA/emb_raw/<plm>/<tag>.pt` | Raw PLM embeddings `[L, d]` |
| `$POC_DATA/emb/<arm>/<tag>/<tag>.pt` | SoloSeq inputs in OpenFold's format `{"representations": {33: [L, 1280]}}` |
| `$POC_DATA/adapter/` | `pdb_seqres.txt` snapshot, `train.fasta`, training embeddings, fitted adapters, reference embeddings |
| `$POC_RUNS/<arm>/{predictions/,timings.json}` | OpenFold outputs (pLDDT in the B-factor column) |
| `$POC_ROOT/verify/` | Verification re-runs (safe to delete) |

## Pipeline

```text
                       inference recipe (PR #44): env, OpenFold v2.2.0, MSA weights, CAMEO inputs, evaluate.py
                                                   │
setup_poc.sh ── prepare_inputs.py ──┬── FASTA (181) ── embed.py ── emb_raw/ ──┬── fit_adapter.py ── emb/<arm>/ ──┐
   packages, weights (sha256)       │                  (ESM-1b, ESM-2 ×4)      └── fit_mlp_adapter.py ── emb/ ──┤
                                    ├── msa_depth/n1…n256, full ── msa_stats.py (N_eff)                         │
                                    └── adapter training set (2,000 PDB chains, pinned)                         │
                                                                                                                 ▼
                       run_arm.sh (config/arms.tsv): tasks 0–9 MSA model on msa_depth/*, tasks 10–18 SoloSeq on emb/*
                                                   │
                       score.py (recipe's ca_metrics) ── analyze.py + figures.py ── verify_results.py
```

## Requirements

| Item | Version / identifier | Notes |
|---|---|---|
| Inference recipe | `../rosette2237-cameo-inference/` with its `setup.sh` completed | Provides `$OF_ROOT` (env, OpenFold clone, weights, CAMEO inputs) |
| Python environment | The recipe's pinned conda env ([environment.yml](../rosette2237-cameo-inference/environment.yml)): Python 3.10.22, PyTorch 2.5.1, CUDA 12.4, NumPy 2.2.6, SciPy 1.15.2 | Reused unchanged |
| OpenFold | v2.2.0, commit `e938c18` | Built by the recipe |
| Extra packages | `fair-esm` 2.0.0, `matplotlib` 3.9.4 + 6 dependencies | [requirements-poc.txt](requirements-poc.txt): hash-pinned wheels, `pip --target $POC_PYLIB` |
| GPUs | OpenFold arms: H100 80 GB / H200 141 GB (`-C HX00`); embeddings/adapters: any NVIDIA ≥ 16 GB | ESM-2 3B peaks at 11.7 GB |
| Scheduler | Slurm (scripts carry `#SBATCH` headers for ICE: partitions `ice-cpu`, `ice-gpu`) | Adjust `-p`/`-C` for other clusters |
| Storage | ~27 GB under `$POC_ROOT` | Plus the recipe's ~30 GB |
| Network | Outbound HTTPS during setup and for the leakage check | S3, dl.fbaipublicfiles.com, files.wwpdb.org |

No other dependencies: tests use the standard library's `unittest`, and `verify_results.py` / `benchmark_summary.py`
need only Python 3 and NumPy.

## Data acquisition

All data are downloaded by the scripts; nothing has to be fetched by hand. Every file is checksummed in `results/`.

| Data | Source | How it is obtained | Verified by |
|---|---|---|---|
| CAMEO targets (181), OpenProteinSet MSAs and template hits, RCSB mmCIFs, `mmcif_cache.json`, `duplicate_pdb_chains.txt` | Inference recipe: archived CAMEO list, `s3://openfold/pdb/`, RCSB | `../rosette2237-cameo-inference/scripts/setup.sh` | Recipe's `data_manifest.tsv`; this PoC's `poc_manifest.tsv` (sequence and MSA sha256) |
| SoloSeq weights `seq_model_esm1b_ptm.pt` (604 MB) | `https://openfold.s3.amazonaws.com/openfold_soloseq_params/` | `setup_poc.sh` | `results/weights.sha256` |
| ESM-1b and ESM-2 35M/150M/650M/3B checkpoints + contact heads (17 GB) | `https://dl.fbaipublicfiles.com/fair-esm/` | `setup_poc.sh` (direct download; upstream's `torch.hub` path points to an archived repository) | `results/weights.sha256` |
| wwPDB `pdb_seqres.txt` | `https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt` | `prepare_inputs.py` (cached in `$POC_DATA/adapter/`) | Snapshot sha256 in `poc_inputs.json`; the chain list is pinned in `adapter_train_chains.tsv` |
| OpenFold's SoloSeq training embeddings (10 files, reference check) and their S3 listing (leakage check) | `s3://openfold/soloseq_embeddings/soloseq_pdb_embeddings/` | `prepare_inputs.py`, `check_soloseq_leakage.py` | `embedding_check.json`, `soloseq_leakage_check.json` |

**Training-set pinning.** wwPDB updates `pdb_seqres.txt` weekly. `prepare_inputs.py` therefore reuses the 2,000 chains in
[results/adapter_train_chains.tsv](results/adapter_train_chains.tsv) (checking their lengths and release dates) instead of
drawing a new sample. With the original snapshot it also re-runs the sampling rule and checks that it reproduces the
list. `--reselect` draws a new training set from the current file.

## Reproduce

Prerequisite: the inference recipe's setup has run once
(`cd ../rosette2237-cameo-inference && sbatch scripts/setup.sh`; see its README). Then, from this directory:

```bash
cd registry/models/openfold/rosette2237-plm-embedding-poc   # every script runs from here (Slurm writes logs relative to it)
bash scripts/run_pipeline.sh --dry-run    # print the dependency chain
bash scripts/run_pipeline.sh              # submit it: setup, 19 arms, embeddings, adapters, checks, scoring
source scripts/config.sh && activate_env && python scripts/check_soloseq_leakage.py   # login node, ~30 s (network)
bash scripts/collect_job_accounting.sh && python scripts/benchmark_summary.py         # after the jobs: cost summary
```

`run_pipeline.sh` submits the following jobs (each script can also be submitted on its own):

| Step | Command | Resources | Time (A5 run) |
|---|---|---|---|
| Setup | `sbatch scripts/setup_poc.sh` | CPU ×4, 32 GB | 3 min (+ 17 GB download on first run) |
| MSA arms + control | `sbatch --array=0-9 scripts/run_arm.sh` | H100/H200 ×1, 1 CPU, 48 GB | 15–23 min per task |
| Embeddings, ridge adapters, N_eff | `sbatch scripts/embed_and_fit.sh` | any NVIDIA ≥ 16 GB, 64 GB | 13 min (V100) |
| SoloSeq arms | `sbatch --array=10-17 scripts/run_arm.sh` | H100/H200 ×1 | ~10 min per task |
| MLP adapter + its arm | `sbatch scripts/fit_mlp_adapter.sh`, then `sbatch --array=18 scripts/run_arm.sh` | GPU | 1 + 10 min |
| RNG-order check | `sbatch scripts/check_rng_order.sh` | H100/H200 | 4 min |
| Scoring, statistics, figures, checks | `sbatch scripts/score_and_analyze.sh` | CPU ×4, 32 GB | 2 min |

To rerun one arm: `sbatch --array=13 scripts/run_arm.sh`. Steps skip downloads that exist and overwrite their own
outputs, so a failed step can simply be resubmitted. Environment overrides (all in [scripts/config.sh](scripts/config.sh)):
`OF_ROOT`, `POC_ROOT`, `POC_DATA`, `POC_RUNS`, `POC_RESULTS`, `RECIPE_DIR`.

**On another cluster:** change the `#SBATCH -p/-C` lines (partition and GPU feature), keep one GPU per task, and set
`OF_ROOT` / `POC_ROOT` to a directory with ~60 GB free. Without Slurm, each step runs as `bash scripts/<step>.sh`
after `source scripts/config.sh`; `run_arm.sh` then needs `TASK=<id>`.

## Verification

Three levels of checks, all re-runnable:

```bash
source scripts/config.sh && activate_env
python -m unittest discover -s tests -v       # 31 unit/integration tests, CPU, ~10 s after imports
python scripts/verify_results.py              # 36 consistency checks of results/ (no GPU, no scratch data)
python scripts/verify_results.py --data       # + checksums of every prediction, MSA and sequence on disk
sbatch scripts/verify_cpu.sh                  # tests + re-run inputs, scoring, statistics; compare with originals
sbatch scripts/verify_gpu.sh                  # re-run embeddings (ESM-1b, ESM-2 650M) and all adapters; compare
POC_RUNS=$POC_ROOT/verify/runs sbatch -J plmpoc-verify-arm -o 'results/logs/verification/%x-%A_%a.out' \
    --array=0,10 scripts/run_arm.sh           # re-run two OpenFold arms into a separate directory, then:
python scripts/compare_outputs.py arms $POC_ROOT/verify msa_n1 soloseq_esm1b
```

- **Unit tests** ([tests/](tests/)) check the interfaces the study depends on against OpenFold's own code: the
  rewritten MSA yields the same `msa`/`deletion_matrix` features as OpenFold's pipeline on the original files;
  OpenFold's SoloSeq loader reads the embedding files we write; depth subsets are nested; the adapter training-set
  rules, the chain-level split, the ridge solver (bias unpenalized), N_eff, the MSA-equivalent-depth interpolation and
  the arm registry behave as specified.
- **`verify_results.py`** checks that `results/` is internally consistent: 2,865 scored predictions covering exactly the
  registry's arms and chain sets, statistics in `summary.json` recomputed from `metrics.csv`, the byte-identity control,
  complete Slurm logs, and the expected form of every validation file.
- **Re-run comparisons** (`compare_outputs.py`) write `results/verification/<stage>.json`.

**Verification run of the finalized code** (2026-12-09; every log's provenance line shows code sha256
`66bf6244c3ab1573`; logs in [results/logs/verification/](results/logs/verification/), reports in
[results/verification/](results/verification/), Slurm records in
[results/verification/job_accounting.tsv](results/verification/job_accounting.tsv)):

| Re-run with the finalized code | Job, hardware | Compared with the original | Result |
|---|---|---|---|
| Unit tests | 7667610, CPU | — | 31/31 pass |
| `prepare_inputs.py` (pinned training set, cached snapshot) | 7667610, CPU | Manifests; 362 FASTA, 1,090 MSA and 109 template files; training FASTA | Byte-identical (7/7) |
| `score.py`, `adapter_diagnostics.py`, `analyze.py` on the original 2,865 predictions | 7667610, CPU | `metrics.csv`, `adapter_diagnostics.json`, `summary.json`, the 3 figures | Byte-identical (6/6) |
| `embed.py` for ESM-1b and ESM-2 650M | 7667611, H100 (original: V100) | 181 test-chain and 2,000 training-chain embeddings; check against OpenFold's embeddings | Max diff 3.4 × 10⁻⁵ / 5.5 × 10⁻⁵ (FP32 rounding across GPU types); reference check 9.5 × 10⁻⁶ (5/5) |
| `fit_adapter.py`, `fit_mlp_adapter.py`, `msa_stats.py` on the original embeddings | 7667611, H100 (original: V100 ridge, H200 MLP) | Penalties, fidelity, all 9 sets of SoloSeq inputs, N_eff | Same penalties; R² within 1.2 × 10⁻⁷; ridge inputs within 6 × 10⁻⁸; MLP inputs and raw copies exact; `msa_stats.tsv` identical (16/16) |
| `run_arm.sh` tasks 0 (`msa_n1`) and 10 (`soloseq_esm1b`) | 7667612, H100 (original: H200) | sha256 of every predicted structure in `metrics.csv` | 290/290 byte-identical |
| `verify_results.py --data --weights` | 7668204, CPU | Committed results vs every prediction, MSA, sequence, training FASTA and weight file on disk | 41/41 checks pass |

The verification used 0.69 GPU-hours (H100) and 9 minutes of CPU jobs. Its re-runs are under `$POC_ROOT/verify/`
and can be deleted.

## Compute cost

From Slurm accounting ([results/job_accounting.tsv](results/job_accounting.tsv), all 30 job records including failed
and cancelled ones) and OpenFold's own timings, summarized in [results/benchmark.json](results/benchmark.json):

| Quantity | Value |
|---|---|
| GPU-hours, all A5 jobs | 5.77 (H200 4.63, H100 0.92, V100 0.22) |
| CPU jobs (setup, scoring) | 7.6 min wall time |
| OpenFold MSA model, median s per chain | 6.1 (H200, 981 predictions, incl. two slow-GPU arms), 5.6 (H100, 109); 4.9–5.6 per arm on normal-speed GPUs |
| OpenFold SoloSeq, median s per chain | 1.67 (H200, 1,014), 1.75 (H100, 543) |
| ESM embedding, ms per chain (V100) | ESM-1b 58; ESM-2 35M 9, 150M 15, 650M 42, 3B 154 |
| Peak GPU memory, embeddings | ESM-1b 3.0 GB, ESM-2 3B 11.7 GB |
| Scratch | 27 GB (weights 17, inputs/embeddings 10, predictions 0.4) |

Two OpenFold arms ran on GPUs about 3× slower than the rest (41.9 and 55.2 min instead of ~15); their predictions are
unaffected, and `run_arm.sh` allows 75 minutes.

## Implementation notes

- **Changing only the MSA.** OpenFold reads every `.a3m` in a chain's alignment directory in `os.listdir()` order and
  drops repeated aligned sequences. `prepare_inputs.dedup_msa` rebuilds exactly that MSA; the depth series keeps the
  query plus the first N−1 rows of one seeded permutation (nested subsets) and copies the original a3m lines verbatim,
  which preserves insertion columns. The full rewrite (`msa_full_rewrite`) must, and does, reproduce the recipe's
  predictions byte for byte.
- **Embedding interface.** `embed.py` extracts the final layer after the final LayerNorm with BOS/EOS removed (as
  `openfold/scripts/precompute_embeddings.py`) and `poc_adapters.save_soloseq_embedding` writes OpenFold's layout,
  `{"representations": {33: [L, 1280]}}` in `<arm>/<tag>/<tag>.pt`. ESM-1b is limited to 1,022 residues (checked).
- **Adapters.** Per-residue linear map with bias ESM-2 → ESM-1b, closed-form ridge in float64 on 509,270 residues of
  2,000 PDB chains; the penalty is chosen on a held-out 20% of chains (whole chains), then refit on all. The MLP adapter
  starts from the ridge map fitted on the training split only (so validation stays held out) and learns a residual.
  Both use the same split and solver code (`poc_adapters.py`).
- **Arm registry.** `config/arms.tsv` replaces the arm list hard-coded in `run_arm.sh` and the name-prefix rules
  `score.py` / `analyze.py` used to decide which chains an arm covers.
- **Statistics.** All CIs are percentile bootstraps over chains with one generator (seed 0) consumed in a fixed order,
  so `summary.json` is bit-reproducible for a fixed set of arms (adding an arm shifts later CIs in the third decimal).
- **Safety of downloaded files.** Embedding files, including OpenFold's published reference embeddings, are loaded with
  `torch.load(weights_only=True)`; model checkpoints are loaded only after their sha256 has been verified.
- **Provenance.** Every job log starts with a `provenance:` line: host, date, git commit (marked `+uncommitted` when the
  tree is dirty), a sha256 of `config/`, `scripts/` and `tests/` (`code_hash` in `config.sh`), and the data/output paths.

## Troubleshooting

Problems met during the study and how they were handled (logs of failed runs in
[results/logs/troubleshooting/](results/logs/troubleshooting/), job states in [results/slurm_jobs.tsv](results/slurm_jobs.tsv)):

| Symptom | Cause | Fix |
|---|---|---|
| All jobs pending with reason `Priority`, every GPU allocated | Course load; free GPUs had 0–2 free CPU cores next to them | GPU jobs ask for 1 CPU and short limits; embeddings accept any ≥ 16 GB NVIDIA GPU |
| `AttributeError: 'ProteinBertModel' object has no attribute 'embed_dim'` (job 7301866) | ESM-1b stores its width in `model.args.embed_dim`, ESM-2 in `model.embed_dim` | `embed.py` reads either |
| An arm hits its time limit | Some H200 GPUs run ~3× slower (node `atl1-1-03-017-16-0` twice) | `run_arm.sh` allows 75 min and fails if any prediction is missing |
| MLP "validation" R² too good (job 7302831) | The starting ridge map had been refit on all chains, including validation | The MLP now starts from a ridge fit on the training split (shared split code) |
| Process killed with exit 137 on a login node | ICE login nodes cap each user at 4 GiB | Run `adapter_diagnostics.py` inside `score_and_analyze.sh` |
| `config.sh: the OpenFold inference recipe (PR #44) was not found` | The PoC directory is checked out without the recipe next to it | Check out a branch that contains both directories, or set `RECIPE_DIR` |
| `pinned training chains are not in pdb_seqres.txt` | A pinned PDB entry was obsoleted in a newer wwPDB snapshot | Restore the original snapshot (sha256 in `poc_inputs.json`) or rerun with `--reselect` (new training set) |
| A prediction differs from a previous run with the same seed | OpenFold's RNG stream depends on the other chains in the run | Rerun with the same target set and order (see `check_rng_order.sh`) |

## Known limitations

**Scientific**

- One seed (42) per arm and one random subsample per depth; CIs cover chain sampling only. Rerunning a hard chain alone
  moved its lDDT-Cα by 0.026, so differences below ~0.01 between arms should not be over-read.
- The 72 post-snapshot chains have no MSA baseline; only SoloSeq arms cover them.
- OpenFold's MSA weights may have seen the 109 MSA chains in training (the recipe found no sign of inflation: OpenFold ≈
  AlphaFold2); SoloSeq's PDB training data ends 2021-08-18 and contains none of the 181 chains.
- The adapter training pool excludes identical sequences, not homologs; validation R² is therefore optimistic
  (MLP: 0.43 on held-out PDB chains vs 0.36 on the test chains). The adapters are per-residue and never see structures.
- Why a low-fidelity ridge map beats native ESM-1b is only partly explained (SoloSeq's input projection).
- The triage thresholds are evaluated on the same 109 chains they would be tuned on.
- Monomers ≤ 700 residues, no relaxation, Cα-based metrics only.

**Technical**

- The PoC depends on the inference recipe's directory (environment, inputs, `evaluate.ca_metrics`); it is not
  self-contained and PR #77 is stacked on PR #44.
- OpenFold v2.2.0's run-order RNG dependence is documented, not fixed: byte-for-byte reproduction requires the same
  chain set and order per run.
- The Slurm headers target Georgia Tech ICE (partitions, GPU features); other clusters need edits.
- PyTorch does not guarantee bitwise-deterministic training on GPUs, so `compare_outputs.py` judges the MLP adapter
  by fidelity within a tolerance. (In the verification re-run on an H100 it reproduced the H200 original exactly.)
- `check_soloseq_leakage.py` lists a live S3 bucket; if OpenFold changes that bucket, the result may change.
- The verification re-ran 2 of the 19 OpenFold arms (one MSA, one SoloSeq), not all of them; the other 17 are covered
  by checksums of their outputs (`verify_results.py --data`), not by re-execution.

## Continuing the work

- **Add a PLM:** add its checkpoint to `MODELS` in `embed.py`, `setup_poc.sh` and `weights.sha256`; add a source to
  `SOURCES` in `fit_adapter.py`; add an arm row to `config/arms.tsv` (inputs `emb/<name>_adapter`); add it to
  `EMBEDDING_ARMS` in `analyze.py` (and `ESM2` in `figures.py` for the scaling figure).
- **Add an arm of an existing kind:** add a row to `config/arms.tsv`; `run_arm.sh`, `score.py`, `analyze.py` and the
  tests pick it up. Run `python -m unittest discover -s tests` and `python scripts/verify_results.py` afterwards.
- **Next research steps** (from the PoC report): train the adapter (or only SoloSeq's 1,280 → 512 input layer) with
  OpenFold's structure loss; larger PLMs through the same adapter; per-chain reseeding in OpenFold to remove the
  run-order dependence; MSAs for the 72 post-snapshot chains (e.g. ColabFold MMseqs2) and a multi-seed noise estimate;
  a foundry recipe FASTA → ESM-2 → adapter → SoloSeq → pLDDT triage → MSA fallback.

## Changes in the finalization

Compared with the PoC as first committed (`d734cb2`), without changing any experimental result:

- **Refactoring:** shared `poc_common.py` / `poc_adapters.py` (one implementation of the split, ridge solver, fidelity
  metric and embedding writer, previously copied across four scripts); plotting moved to `figures.py`; the RNG-check
  comparison moved out of a shell heredoc into `compare_rng_order.py`; no script reads environment variables at import.
- **Single arm registry** `config/arms.tsv` used by `run_arm.sh`, `score.py`, `analyze.py` and the tests.
- **Error handling:** `config.sh` fails clearly without the inference recipe; `run_arm.sh` validates the task id and
  inputs before using a GPU and fails if any prediction is missing; GPU scripts check for CUDA; the ESM-1b length limit
  is checked; embedding files are validated (shape, finite) before they are written; downloaded embeddings are loaded
  with `weights_only=True`; the leakage check retries and exits non-zero on a hit.
- **Reproducibility:** pinned adapter training set (was drawn from the live wwPDB file); training FASTA sha256 recorded;
  `POC_DATA` / `POC_RUNS` / `POC_RESULTS` overridable for side-by-side re-runs; provenance line with a code hash in
  every log; `--models` for partial embedding re-runs that keep the other entries.
- **Testing and verification:** 31 unit/integration tests; `verify_results.py` (36 checks; 41 with `--data --weights`);
  `verify_cpu.sh`, `verify_gpu.sh`, `compare_outputs.py`; the re-run results are in `results/verification/`.
- **Benchmarking and evidence:** `slurm_jobs.tsv`, `job_accounting.tsv` (sacct), `benchmark.json`.
- **Usability and documentation:** `run_pipeline.sh` (one-command submission, `--dry-run`); foundry recipe and benchmark
  YAML; `results/README.md` index; this README.

## Licenses and citations

OpenFold code Apache-2.0; OpenFold and SoloSeq weights, OpenProteinSet and SoloSeq embeddings CC BY 4.0; ESM-1b and
ESM-2 weights and `fair-esm` MIT; PDB data CC0 1.0. This directory adds no new license constraints.

Cite Ahdritz *et al.*, *Nature Methods* 21, 1514–1524 (2024) (OpenFold); Rives *et al.*, *PNAS* 118, e2016239118 (2021)
(ESM-1b); Lin *et al.*, *Science* 379, 1123–1130 (2023) (ESM-2); Haas *et al.*, *Proteins* 86, 387–398 (2018) (CAMEO).
