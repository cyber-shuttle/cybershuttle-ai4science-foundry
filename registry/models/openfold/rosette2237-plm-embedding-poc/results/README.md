# Results index

Everything in this directory was produced by the scripts in [../scripts/](../scripts/) on Georgia Tech ICE
(runs 2026-11-24/25; verification re-runs 2026-12-09). Large files (predictions, embeddings, MSAs, weights) stay
in scratch under `$POC_ROOT` and are tied to these files by sha256 checksums. `python scripts/verify_results.py`
checks that the files below agree with each other; `--data` also checks them against the files in scratch.

## Experimental results

| File | Content | Written by |
|---|---|---|
| [metrics.csv](metrics.csv) | One row per arm × chain (2,865 rows): lDDT-Cα, GDT-TS, Cα-RMSD, mean pLDDT, OpenFold GPU seconds, sha256 of the predicted PDB file | `score.py` |
| [summary.json](summary.json) | Per-arm statistics per target group (`msa109`, `post72`, `all181`) with 95% bootstrap CIs; paired differences vs full MSA and vs ESM-1b; MSA-equivalent depth; N_eff correlations; pLDDT triage; low-N_eff chains; node and log of each arm | `analyze.py` |
| [figures/msa_depth_curve.png](figures/msa_depth_curve.png) | Accuracy vs MSA depth with the SoloSeq arms as horizontal lines (report Figure 1) | `figures.py` |
| [figures/per_target_neff.png](figures/per_target_neff.png) | Per-chain lDDT-Cα, full MSA vs ESM-1b, against N_eff (Figure 2) | `figures.py` |
| [figures/adapter_scaling.png](figures/adapter_scaling.png) | Adapter fidelity and SoloSeq accuracy per ESM-2 size (Figure 3) | `figures.py` |
| [adapter_metrics.json](adapter_metrics.json) | Ridge adapters: penalty scan on the validation chains, chosen penalty, fidelity (R², cosine) on validation and test chains | `fit_adapter.py` |
| [adapter_metrics_mlp.json](adapter_metrics_mlp.json) | MLP adapter: training curve, starting point (= train-split ridge), fidelity | `fit_mlp_adapter.py` |
| [adapter_diagnostics.json](adapter_diagnostics.json) | Fidelity of every SoloSeq input in raw ESM-1b space and through SoloSeq's 512-row input projection | `adapter_diagnostics.py` |
| [msa_stats.tsv](msa_stats.tsv) | N_seq and N_eff (80% identity) of each of the 109 full MSAs | `msa_stats.py` |

## Validation checks

| File | Content | Written by |
|---|---|---|
| [embedding_check.json](embedding_check.json) | Our ESM-1b embeddings vs OpenFold's published SoloSeq training embeddings (10 chains): max abs difference, cosine | `embed.py` |
| [soloseq_leakage_check.json](soloseq_leakage_check.json) | SoloSeq's 120,450 PDB training embeddings: date range, and whether any test chain (or identical sequence) is among them | `check_soloseq_leakage.py` |
| [rng_order_check.json](rng_order_check.json) | Three chains rerun alone vs in the 109-chain run: byte identity and lDDT-Cα | `compare_rng_order.py` |

## Inputs and provenance

| File | Content | Written by |
|---|---|---|
| [poc_manifest.tsv](poc_manifest.tsv) | The 181 test chains: group, CAMEO date, length, sequence sha256, deduplicated MSA size, full-MSA sha256 | `prepare_inputs.py` |
| [poc_inputs.json](poc_inputs.json) | wwPDB `pdb_seqres.txt` snapshot sha256, candidate pool size, training-set mode and FASTA sha256, reference embeddings, depths, seeds, cutoff | `prepare_inputs.py` |
| [adapter_train_chains.tsv](adapter_train_chains.tsv) | The 2,000 adapter training chains (pinned: reused on every rerun) | `prepare_inputs.py` |
| [weights.sha256](weights.sha256) | sha256 of the SoloSeq and ESM checkpoints; `setup_poc.sh` verifies every download against it | `setup_poc.sh` |
| [embedding_timings.json](embedding_timings.json) | Load time, embedding time per chain, peak GPU memory and GPU of each PLM | `embed.py` |

## Compute and execution evidence

| File | Content | Written by |
|---|---|---|
| [slurm_jobs.tsv](slurm_jobs.tsv) | Every Slurm job of the study, its step and its status (final, failed, cancelled, superseded) | by hand, from `$POC_ROOT/submissions.txt` |
| [job_accounting.tsv](job_accounting.tsv) | `sacct` records of those jobs: state, exit code, submit/start/end, elapsed, time limit, node, GPU type | `collect_job_accounting.sh` |
| [benchmark.json](benchmark.json) | GPU-hours by step and GPU type, queue waits, OpenFold seconds per target by model and GPU, embedding cost per PLM | `benchmark_summary.py` |
| [logs/](logs/) | Slurm logs of every final run (setup, embeddings, 19 arms, MLP adapter, RNG check, scoring) | Slurm |
| [logs/troubleshooting/](logs/troubleshooting/) | Logs of the failed, cancelled and superseded runs (see the README's troubleshooting table) | Slurm |
| [logs/verification/](logs/verification/) | Logs of the verification re-runs of the finalized code (jobs 7667610–7667612, 7668204; `compare-arms-7667612.out` from the login node) | Slurm |
| [verification/](verification/) | Verification reports: `verify_results.json` (41 consistency and on-disk checksum checks) and `prep.json`, `analysis.json`, `embed.json`, `fit.json`, `arms.json` (re-runs vs originals); `job_accounting.tsv` (sacct of the verification jobs, kept apart from the study's accounting) | `verify_results.py`, `compare_outputs.py`, `sacct` |

## Column and key conventions

- `arm`: an experiment arm from [../config/arms.tsv](../config/arms.tsv); `msa_full` and `msa_full_templates` are the
  inference recipe's canonical runs, scored as references.
- `group`: `msa109` (chains with OpenProteinSet MSAs) or `post72` (released after its snapshot, no MSA); `all181` = both.
- lDDT-Cα, GDT-TS ∈ [0, 1]; Cα-RMSD in Å after superposition; pLDDT ∈ [0, 100] (mean over Cα atoms);
  `inference_s` = OpenFold's own per-target GPU timing (`timings.json`).
- CIs: 95% percentile bootstrap over targets (10,000 resamples; 2,000 for the MSA-equivalent depth), seed 0.
