# ClimaX Analog Forecast on PACE ICE

This proof-of-concept compares:

- persistence;
- training climatology;
- raw ERA5 `geopotential_500` cosine analogs;
- frozen pretrained pooled-ClimaX cosine analogs.

It uses a chronological train/test split and a 72-hour target. It does not train or
fine-tune ClimaX.

## 1. Start the PACE GPU allocation

For embedding extraction, request a V100 explicitly:

```bash
srun --account="<YOUR_PACE_ACCOUNT>" \
  --partition=ice-gpu \
  --gres=gpu:v100:1 \
  --cpus-per-task=4 \
  --mem=32G \
  --time=01:00:00 \
  --pty bash
```

Inside the allocation, initialize the environment:

```bash
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
export PROJECT_DIR="$HOME/scratch/climax-reproduction"
export WORKFLOW_DIR="$HOME/scratch/climax-inference/registry/models/climax/purvikathalkar-global-forecast/workflows/climax-global-forecast"
export FORECAST_DATA="$PROJECT_DIR/data/geopotential_forecast_npz"
export EMBEDDING_DATA="$PROJECT_DIR/data/geopotential_npz_2016_test"
export CLIMAX_SOURCE="$PROJECT_DIR/ClimaX"
export CHECKPOINT="$PROJECT_DIR/checkpoints/5.625deg.ckpt"
export ANALOG_DIR="$PROJECT_DIR/runs/climax-analog-forecast"

cd "$WORKFLOW_DIR"
conda activate "$HOME/scratch/.conda/envs/climax-inference"
```

Stop here unless the following paths exist:

```bash
test -d "$FORECAST_DATA" || { echo "Missing prepared forecast data: $FORECAST_DATA"; exit 1; }
test -d "$EMBEDDING_DATA" || { echo "Missing prepared embedding data: $EMBEDDING_DATA"; exit 1; }
test -f "$CHECKPOINT" || { echo "Missing checkpoint: $CHECKPOINT"; exit 1; }
test -d "$CLIMAX_SOURCE/src" || { echo "Missing ClimaX source: $CLIMAX_SOURCE"; exit 1; }
mkdir -p "$ANALOG_DIR"
```

If either prepared directory is missing, return to the [main PACE runbook](../../../../README.md),
steps 4 and 5, and run the documented downloads and preprocessing first.

## 2. Generate persistence and climatology baselines

This CPU-only command does not require a GPU but must use the active Conda environment:

```bash
python "$WORKFLOW_DIR/scripts/baseline_forecast.py" \
  --data-dir "$FORECAST_DATA" \
  --output-dir "$ANALOG_DIR/baseline" \
  --variable geopotential_500 \
  --split test \
  --lead-hours 72 \
  --num-samples 32 \
  --sample-stride 24
```

Inspect and verify the baseline outputs:

```bash
test -f "$ANALOG_DIR/baseline/baseline-forecast.npz"
test -f "$ANALOG_DIR/baseline/metrics.json"
test -f "$ANALOG_DIR/baseline/baseline-forecast.svg"
cat "$ANALOG_DIR/baseline/metrics.json"
ls -lh "$ANALOG_DIR/baseline"
```

## 3. Prepare the complete reference embedding archive

The saved historical metrics were generated with a partial ClimaX reference
archive. Raw retrieval uses every valid training initial state, while the
embedding source archive and complete `sample_indices` for that run are not
preserved. The current runner requires embeddings for every valid training
reference initial index and rejects incomplete coverage.

The existing embedding extractor selects one shard and a requested sample
sequence. Extend or invoke extraction to process all training shards and
concatenate the pooled vectors while retaining each sample's global training
array index. Verify that the archive indices exactly cover the runner's valid
reference initial indices before using it. Saving only 32 training vectors is
insufficient. Store the generated archive under a new filename; do not overwrite
or mix the historical outputs.

```bash
exit

cd "$HOME/scratch/climax-inference/registry/models/climax/purvikathalkar-global-forecast/workflows/climax-global-forecast"
export PROJECT_DIR="$HOME/scratch/climax-reproduction"
export EMBEDDING_DATA="$PROJECT_DIR/data/geopotential_npz_2016_test"
export FULL_REFERENCE_EMBEDDINGS="$PROJECT_DIR/runs/climax-analog-reference-embeddings-full/climax-embeddings.npz"
mkdir -p "$PROJECT_DIR/runs/climax-analog-reference-embeddings-full"
```

After extending extraction, place the combined archive at
`$FULL_REFERENCE_EMBEDDINGS`. Confirm `pooled_embeddings` has one row for every
valid initial index and that `sample_indices` contains the exact indices with no
duplicates or missing values.

## 4. Extract evaluation embeddings

Submit an evaluation embedding job using four array steps per 24-hour sample:

```bash
export EMBED_SPLIT=test
export EMBED_TIME_INDEX=0
export EMBED_NUM_SAMPLES=32
export EMBED_SAMPLE_STRIDE=4
export OUTPUT_DIR="$PROJECT_DIR/runs/climax-analog-evaluation-embeddings"
mkdir -p logs "$OUTPUT_DIR"

sbatch --account="<YOUR_PACE_ACCOUNT>" slurm/embed.sbatch
squeue --me

# After job completion:
test -f "$OUTPUT_DIR/climax-embeddings.npz"
test -f "$OUTPUT_DIR/metrics.json"
cat "$OUTPUT_DIR/metrics.json"
```

The evaluation embedding indices must match the analog experiment's
`--time-index` and `--sample-stride-hours` values. The commands below use
index 0 and 24-hour spacing.

These paths use 6-hour prepared data arrays. Therefore:

- `EMBED_SAMPLE_STRIDE=4` produces embedding indices `[0, 4, 8, ...]`,
  corresponding to 24-hour spacing;
- `EMBED_SAMPLE_STRIDE=24` produces `[0, 24, 48, ...]`, corresponding to
  144-hour spacing.

Do not reuse the existing embedding archive from a job that used
`EMBED_SAMPLE_STRIDE=24` as the evaluation archive for the command in step 5.

## 5. Run the analog experiment

Enter a CPU allocation:

```bash
srun --account="<YOUR_PACE_ACCOUNT>" \
  --cpus-per-task=4 \
  --mem=16G \
  --time=01:00:00 \
  --pty bash
```

Initialize variables and run:

```bash
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/scratch/.conda/envs/climax-inference"

export PROJECT_DIR="$HOME/scratch/climax-reproduction"
export WORKFLOW_DIR="$HOME/scratch/climax-inference/registry/models/climax/purvikathalkar-global-forecast/workflows/climax-global-forecast"
export FORECAST_DATA="$PROJECT_DIR/data/geopotential_forecast_npz"
export FULL_REFERENCE_EMBEDDINGS="$PROJECT_DIR/runs/climax-analog-reference-embeddings-full/climax-embeddings.npz"
export EVALUATION_EMBEDDINGS="$PROJECT_DIR/runs/climax-analog-evaluation-embeddings/climax-embeddings.npz"
export ANALOG_DIR="$PROJECT_DIR/runs/climax-analog-forecast"
export ANALOG_OUTPUT="$ANALOG_DIR/matched-reference-results"

cd "$WORKFLOW_DIR"
mkdir -p "$ANALOG_OUTPUT"

test -f "$FULL_REFERENCE_EMBEDDINGS" || { echo "Missing complete reference embeddings"; exit 1; }
test -f "$EVALUATION_EMBEDDINGS" || { echo "Missing evaluation embeddings"; exit 1; }

python experiments/climax-analog-forecast/scripts/run_experiment.py \
  --data-dir "$FORECAST_DATA" \
  --output-dir "$ANALOG_OUTPUT" \
  --reference-embeddings "$FULL_REFERENCE_EMBEDDINGS" \
  --evaluation-embeddings "$EVALUATION_EMBEDDINGS" \
  --reference-split train \
  --evaluation-split test \
  --lead-hours 72 \
  --time-step-hours 6 \
  --time-index 0 \
  --num-samples 32 \
  --sample-stride-hours 24 \
  --k-values 1 3 5

python experiments/climax-analog-forecast/scripts/visualize_results.py \
  --metrics "$ANALOG_OUTPUT/metrics.json" \
  --output "$ANALOG_OUTPUT/metrics-comparison.svg"
```

## 6. Verify and inspect results

```bash
test -f "$ANALOG_OUTPUT/analog-forecast.npz"
test -f "$ANALOG_OUTPUT/climax-analog-forecast.npz"
test -f "$ANALOG_OUTPUT/metrics.json"
test -f "$ANALOG_OUTPUT/forecast-comparison.svg"
test -f "$ANALOG_OUTPUT/analog-retrieval.svg"
test -f "$ANALOG_OUTPUT/metrics-comparison.svg"

cat "$ANALOG_OUTPUT/metrics.json"
ls -lh "$ANALOG_OUTPUT"
```

Copy the SVG files to a browser or download them locally.

Embedding archives must contain `pooled_embeddings`, `sample_indices`, and
`variable`. Reference and evaluation embeddings must use disjoint chronological
splits.

## 7. Run local tests

```bash
cd "$WORKFLOW_DIR"
python -m unittest discover -s experiments/climax-analog-forecast/tests -v
python -m unittest discover -s tests -v
```
