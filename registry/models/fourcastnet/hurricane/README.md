# FourCastNet hurricane case study: Florence and Michael (2018)

Tracks two 2018 Atlantic hurricanes in 5-day forecasts and scores them against the [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) best tracks (v04r01). Compares the paper's v0 weights (0.25°) with the models pretrained from scratch in [`../pretraining/`](../pretraining/) (1.5°).

- Start dates: Florence 2018-09-09, 09-10, 09-11 00 UTC; Michael 2018-10-07 (the paper's start date for Michael), 10-08 00 UTC.
- Tracker: the sea-level pressure minimum within 400 km of a first guess (the last position plus the last 6 h motion), starting from the IBTrACS position at lead 0. Intensity is the pressure at that minimum and the highest 10 m wind within 300 km.
- References: the same tracker run on ERA5 at 0.25° and 1.5°, which shows how much of the error comes from the grid alone, and a "no motion" baseline that keeps the storm at its starting position.

## Run

Needs the env from the main [README](../README.md) and the pretrained runs. From the repo root on PACE:

```bash
source scripts/fourcastnet_research_config.env
# CPU job: IBTrACS, land-sea mask, 0.25° ERA5
JID=$(env -u SBATCH_PARTITION -u SBATCH_GRES sbatch -A coc -q coc-ice --parsable scripts/fourcastnet_hurricane_prefetch.sbatch)
# GPU job: v0 inference + tracking for all runs in $PRETRAIN_DIR/runs
sbatch --dependency=afterok:$JID scripts/fourcastnet_hurricane.sbatch
```

Results land in `<jobid>/`: `results.txt` (track error by lead, lowest pressure and highest wind per forecast), `tracks.json`, `tracks.png`, `intensity.png`, `track_error.png`.
