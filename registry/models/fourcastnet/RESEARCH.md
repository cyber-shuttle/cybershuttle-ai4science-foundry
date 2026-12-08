# FourCastNet research: data scaling and hurricane tracks

Builds on the inference workflow in [README.md](README.md) ([PR #31](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/31)), which must be merged or checked out first. Two parts:

1. **[Pretraining from scratch](pretraining/)**: how much ERA5 does FourCastNet need? The NVlabs AFNO model trained from scratch at 1.5° on 1, 2, 4, 8 and 16 years, scored on 2018 against ERA5 and persistence.
2. **[Hurricane case study](hurricane/)**: can these models, and the paper's v0 weights, track real hurricanes? Florence and Michael (2018) scored against IBTrACS best tracks.

## Status

| Part | State | Results |
|---|---|---|
| Pretraining, 10k steps (1–16 y) | done | [`pretraining/eval-7242287/`](pretraining/eval-7242287/) |
| Pretraining, 40k steps (1 y, 16 y) | done | same |
| Pretraining, 40k steps (4 y, 8 y) | not run | |
| Hurricane tracks (Florence, Michael; 5 start dates) | done | [`hurricane/7621149/`](hurricane/7621149/) |

Results:

- **Data scaling.** At 10k steps more data barely helps (z500 24 h RMSE 424 → 389 m²/s², all worse than persistence after 72 h). At 40k steps 16 years beats 1 year clearly (z500 72 h 335 vs 525) and both beat persistence at every lead. Training length matters more than data size until the model is trained long enough.
- **Hurricane tracks.** Mean track error at 120 h: v0 353 km, 16y-40k 665 km, 1y-40k 847 km, no-motion baseline 2,462 km. All 10k-step models lose the storm by 72 h. The tracker itself is accurate (ERA5 0.25°: 18–28 km), and the 1.5° grid alone costs 50–100 km.
- **Hurricane intensity.** Every source is far too weak. ERA5 itself bottoms out at 971 hPa for Florence and 979 hPa for Michael (real 937 and 920), so no ERA5-trained model can do better. v0 follows ERA5 for Florence but does not deepen Michael; the 1.5° models stay near 995–1003 hPa.

## Implementation

| File | Does |
|---|---|
| `scripts/fourcastnet_research_config.env` | Research settings; loads the inference config first |
| `scripts/fourcastnet_pretrain_prefetch.py`, `_stats.py`, `_data.sbatch` | 1.5° ERA5 per year to `.npy`, normalization stats (CPU jobs) |
| `scripts/fourcastnet_pretrain.py`, `.sbatch` | Trains one model: `sbatch scripts/fourcastnet_pretrain.sbatch <years> [steps]` |
| `scripts/fourcastnet_pretrain_eval.py`, `.sbatch` | RMSE/ACC vs ERA5 and persistence on 2018 |
| `scripts/fourcastnet_hurricane_prefetch.py`, `.sbatch` | IBTrACS, land-sea mask, 0.25° ERA5 for the storm start dates (CPU job) |
| `scripts/fourcastnet_hurricane.py`, `.sbatch` | v0 forecasts, rollouts of the pretrained runs, tracking and scoring |
| `recipes/fourcastnet-pretrain-era5-1.5deg.yaml`, `recipes/fourcastnet-hurricane-tracks.yaml` | Foundry recipes for the two parts |

The model code is NVlabs `networks/afnonet.py` at the pinned commit, imported, not copied.

## Dependencies and data

- Env, NVlabs checkout, v0 weights and `fourcastnet_inference.py` / `fourcastnet_prefetch.py` from PR #31. Set up with its README first.
- 1.5° ERA5: WeatherBench2 `1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr` (about 3.4 GB per year, 18 years).
- 0.25° ERA5: the WeatherBench2 zarr used by PR #31, only the forecast windows.
- Best tracks: [IBTrACS v04r01](https://www.ncei.noaa.gov/products/international-best-track-archive) North Atlantic CSV; the sha256 is in the prefetch log.

All downloads run as CPU jobs on `coc-cpu` (compute nodes have internet). Nothing large is committed.

## Run

From the repo root on PACE, after the PR #31 setup: follow [pretraining/README.md](pretraining/README.md), then [hurricane/README.md](hurricane/README.md). GPU cost per model on a V100 16 GB: about 1.5 h for 10k steps, 6 h for 40k steps (Slurm epilog in `pretraining/fcn-pt-*.out`). The hurricane job takes minutes.

## Limitations

- 1.5° and 10k–40k steps, against the paper's 0.25° and much longer training, so absolute skill is far below the paper.
- One seed per setting and 40 test dates; small differences between data sizes may be noise.
- The pretrained models use their own normalization stats; the v0 `t500` stats quirk (see README.md) does not affect them.
- Hurricane intensity is limited by the grid: ERA5 itself underestimates peak winds and pressure drops, more so at 1.5°. Track error is the fairer score.
- Two storms and five start dates are a case study, not a statistic.

## Continuing this work

- Checkpoints are not committed (about 250 MB each). Retrain with `sbatch scripts/fourcastnet_pretrain.sbatch <years> <steps>`; `config.json` and `log.csv` in `pretraining/runs/` record each run's settings and loss curve.
- Add a storm: put its name in `HURRICANE_STORMS` and its start dates (00 UTC, at a 6-hourly IBTrACS point) in `HURRICANE_INITS`, then rerun both hurricane jobs. Storms outside 2018 also need that year's 1.5° data and `PRETRAIN_TEST_YEAR`.
- Add a model: any checkpoint saved by `fourcastnet_pretrain.py` can be passed to `fourcastnet_hurricane.sbatch` and `fourcastnet_pretrain_eval.sbatch` as a run dir.
- Tracker settings (`SEARCH_KM`, `WIND_KM`) are constants at the top of `fourcastnet_hurricane.py`.

## Next steps

- 4 y and 8 y at 40k steps to finish the scaling curve.
- Longer training, then fine-tune at 0.25° and compare with v0.
- More storms (all 2018 Atlantic and Pacific hurricanes), and an ensemble for Michael as in the paper.
