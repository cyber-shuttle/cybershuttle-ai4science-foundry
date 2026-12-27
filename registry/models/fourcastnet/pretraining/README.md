# FourCastNet pretraining from scratch: how much data does it need?

Trains the NVlabs AFNO architecture (patch 4, embed 768, depth 12) from scratch on 1.5° ERA5 (120 × 240) with 1, 2, 4, 8 and 16 years of data (ending 2015), the same number of steps each. Validation year 2016, test year 2018 (40 start dates, 9 days apart). Scored with lat-weighted RMSE and ACC vs ERA5 and persistence.

Data: WeatherBench2 `1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr` (same 20 variables as the 0.25° model, about 3.4 GB per year as `.npy`).

## Run

Needs the env from the main [README](../README.md). From the repo root on PACE:

```bash
# 1. data (CPU): one year per array task, then normalization stats
JID=$(env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice --parsable --array=0-16,18 scripts/fourcastnet_pretrain_data.sbatch)
env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice --dependency=afterok:$JID scripts/fourcastnet_pretrain_data.sbatch

# 2. smoke test: 1 year, 200 steps
source scripts/fourcastnet_research_config.env
sbatch scripts/fourcastnet_pretrain.sbatch 1 200

# 3. one run per data size
for n in $PRETRAIN_SIZES; do sbatch scripts/fourcastnet_pretrain.sbatch $n; done

# 4. score
sbatch scripts/fourcastnet_pretrain_eval.sbatch $PRETRAIN_DIR/runs/*y-*
```

Logs and results land here: `fcn-pt-*.out`, `runs/<N>y-<jobid>/{config.json,log.csv}`, `eval-<jobid>/{results.txt,rmse_vs_lead.png,rmse_vs_years.png,loss_curves.png}`.
