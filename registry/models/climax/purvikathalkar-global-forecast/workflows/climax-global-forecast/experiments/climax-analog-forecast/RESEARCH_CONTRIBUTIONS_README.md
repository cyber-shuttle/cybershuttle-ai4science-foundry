# ClimaX Analog Forecast Research (Assignment 6)

## Research question and current status

The experiment asks whether frozen pretrained ClimaX mean-pooled representations
can retrieve useful historical analogs for 72-hour ERA5 `geopotential_500`
forecasts. It compares cosine retrieval using raw standardized fields with
retrieval using ClimaX embeddings, alongside persistence and training-climatology
baselines.

The prepared data step is 6 hours; the 72-hour target is 12 array steps later.
The evaluation states are sampled every 24 hours (four array steps), from the
chronological 2016 test split. The saved metrics use 32 evaluation initial states.
The best recorded baseline is persistence (weighted RMSE 370.143852); raw analog
k=5 is 1063.467028 and ClimaX analog k=5 is 1082.297291.

The raw reference uses all valid training initial states, however the saved raw-versus-ClimaX score difference is not currently controlled for reference population.

## Research code, notebooks, configurations, and supporting artifacts

All Assignment 6 research implementation and evidence is in this experiment
directory:

- `scripts/run_experiment.py`: time alignment, split checks, baselines, analog
  retrieval, metrics, and forecast artifact generation.
- `scripts/visualize_results.py`: weighted-RMSE comparison chart generation.
- `configs/experiment.yaml`: default experiment configuration.
- `tests/test_run_experiment.py`: alignment, retrieval, metric, synthetic-run,
  and complete-reference coverage tests.
- `README.md`: detailed PACE experiment commands and reference coverage guidance.
- `results/metrics.json`: exact metrics, evaluation indices, retrieval indices,
  and available reference-coverage provenance.
- `results/analog-forecast.npz` and `results/climax-analog-forecast.npz`:
  recorded forecasts, inputs, targets, baselines, and indices.
- `results/*.svg`: forecast maps, retrieval visualization, and metrics chart.

## Execution evidence inventory

### Analog experiment artifacts

The experiment's output directory contains:

| Artifact                             | Evidence                                                                                                               |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `results/metrics.json`               | Completed run configuration, 32 evaluation indices and targets, retrieval indices/scores, and all weighted-RMSE values |
| `results/analog-forecast.npz`        | Inputs, targets, persistence, climatology, raw forecasts, and selected indices                                         |
| `results/climax-analog-forecast.npz` | ClimaX analog forecast arrays for k=1, 3, and 5                                                                        |
| `results/forecast-comparison.svg`    | Map comparison of the first evaluation forecast                                                                        |
| `results/analog-retrieval.svg`       | Example raw analog retrieval                                                                                           |
| `results/metrics-comparison.svg`     | Weighted-RMSE bars for all recorded methods                                                                            |

These are the outputs for the analog metrics in the research report. The report's analog RMSE values come from the saved
`results/metrics.json`.

### PACE embedding and baseline runs

The PACE logs under
[`workflows/climax-global-forecast/logs/`](../../logs/) document development
iterations and successful encoder inference:

| Job     | Log                                                                                                        | Recorded outcome                                                                                                                              |
| ------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 6209668 | [`6209668.out`](../../logs/climax-embed-6209668.out), [`6209668.err`](../../logs/climax-embed-6209668.err) | Initial data path had no NPZ test shards; used to correct the input path                                                                      |
| 6209869 | [`6209869.out`](../../logs/climax-embed-6209869.out), [`6209869.err`](../../logs/climax-embed-6209869.err) | Strict load exposed legacy `channel_*` versus `var_*` checkpoint names; a specific mapping was added while retaining strict loading           |
| 6209904 | [`6209904.out`](../../logs/climax-embed-6209904.out), [`6209904.err`](../../logs/climax-embed-6209904.err) | Initial repeat check rejected tiny numerical differences                                                                                      |
| 6209926 | [`6209926.out`](../../logs/climax-embed-6209926.out), [`6209926.err`](../../logs/climax-embed-6209926.err) | Repeat-check iteration also rejected tiny numerical differences                                                                               |
| 6209961 | [`6209961.out`](../../logs/climax-embed-6209961.out), [`6209961.err`](../../logs/climax-embed-6209961.err) | Captured repeat-difference magnitude that informed the documented tolerance                                                                   |
| 6209971 | [`6209971.out`](../../logs/climax-embed-6209971.out), [`6209971.err`](../../logs/climax-embed-6209971.err) | Successful 32-sample V100 encoder run; finite, nonconstant, repeat-stable output                                                              |
| 6209978 | [`6209978.out`](../../logs/climax-embed-6209978.out), [`6209978.err`](../../logs/climax-embed-6209978.err) | Independent successful 32-sample V100 run; output SHA-256 matches 6209971: `7965fd2362e4471d1a5bc92f32da040ced27ee5e5f24ae910fe22c5adfcf2158` |
| 6829261 | [`6829261.out`](../../logs/climax-embed-6829261.out), [`6829261.err`](../../logs/climax-embed-6829261.err) | Successful 32-sample V100 encoder extraction with matching model/checkpoint provenance and output digest                                      |

The successful embedding logs above use sample indices `[0, 24, 48, ..., 744]`.
Since the input array step is six hours, this is a 24-array-step (144-hour)
sampling stride and it relates to the encoder execution evidence.

The first successful embedding artifact and its provenance are preserved at
[`results/embeddings-6209978/`](../../../../results/embeddings-6209978/), including
`climax-embeddings.npz` and `metrics.json`. The separate
[`results/climax-pace-6829261/`](../../../../results/climax-pace-6829261/) bundle
contains:

- `embeddings/`: a 32-sample embedding archive and machine-readable metrics;
- `baseline/`: baseline forecasts, metrics, and an SVG map.

The 6829261 baseline metrics identify the artifact as
`baseline_only_not_a_ClimaX_forecast`, report a successful finite-output smoke
test, and record persistence weighted RMSE 925.255464 and training-climatology
weighted RMSE 1251.186838.

## Dependencies and data acquisition

The experiment uses the workflow's pinned
[`environment.yml`](../../environment.yml), including Python 3.8.16, PyTorch
1.12.1, CUDA runtime 11.3.1, NumPy, Lightning, and supporting packages. The
recorded PACE GPU jobs used a V100.

External inputs are not stored in Git:

1. Obtain the 5.625-degree ERA5 fields from the
   [TUM WeatherBench archive](https://dataserv.ub.tum.de/index.php/s/m1524895).
2. Follow the main [workflow README](../../../../README.md), especially its
   sections on environment setup, checkpoint retrieval, data download and
   preprocessing. Keep downloads, caches, data, and model weights on PACE scratch.
3. Use the pressure-level `geopotential` group for the pretrained encoder path;
   the forecast data converter accepts pressure-level or single-level
   `geopotential_500` inputs. Use the documented years.
4. Retrieve the pinned ClimaX source and `5.625deg.ckpt` as described in that
   runbook. Verify the checkpoint SHA-256
   `6393876948b8244e65f8b341474a5a14e4242dd4ff4c1db811700935be347c43`.
5. Prepare the separate embedding and forecast NPZ data directories using the
   documented preprocessing commands.

## Experimental execution

The detailed PACE allocations, baseline generation, embedding jobs, artifact
checks, and CPU analog run are in the experiment
[README.md](README.md). In summary:

1. Activate the pinned environment and verify the ClimaX source, checkpoint, and
   prepared data directories.
2. Submit the GPU embedding job with the `train` and `test` splits, matching
   variable and indices; for 24-hour sampling on six-hour arrays use stride 4.
3. The saved metrics came from a run whose source reference archive is not
   preserved. The current runner requires embeddings for every valid training
   reference state and records complete unique `sample_indices`.
4. Run the experiment after embedding extraction; the runner rejects missing
   reference indices, duplicate archive indices, evaluation-index mismatches,
   and identical reference/evaluation split names.
5. Write new results to a new output directory and preserve the existing saved
   metrics and artifacts unchanged.
6. Run the focused tests and retain stdout/stderr, metrics, archive digests, and
   SVG visualizations with the new results.

## Known limitations and Next Steps

- Compare the full state counts and reference timestamps of the ClimaX reference embedding source file, to confirm raw-versus-ClimaX scores and whether they use identical reference coverages.
- The raw database uses all valid train initial states while the ClimaX source
  workflow produced only a 32-sample subset. Candidate-set mismatch can change
  nearest neighbors and RMSE.
- Currently, the PACE logs show evidence for the embedding extraction and baseline-only runs, not the analog runs. The analog metrics, visualizations, and tests are preserved instead.
- Only one variable, one 72-hour horizon, and 32 test initial states are covered.
  The analog retrieval uses pooled embeddings, cosine similarity, and k <= 5.
- The independent baseline pilot's RMSE differs from the analog experiment's
  baseline metrics and is not part of the analog comparison.

Recommended work for future researchers:

1. Extend embedding extraction across all training shards; persist split, archive
   hashes, all array indices, and source timestamps.
2. Require exact raw/embedding reference-index equality and disjoint train/test
   populations; retain the complete-coverage invariant.
3. Run with complete reference coverage into a new results directory, with
   preserved PACE logs and environment provenance.
4. Extend evaluation across years, seasons, variables, horizons, k values, and
   representation types; quantify uncertainty across initial states.
5. Compare model and baseline metrics only when data split, normalization, target
   alignment, and sample population are identical.

## Contribution separation

I worked on the ClimaX model independently. The original inference work is in [PR #42](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/42). The research contribution is in [PR #\_\_](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry). [to be updated].
