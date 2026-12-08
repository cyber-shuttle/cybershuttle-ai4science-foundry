# CHGNet and MACE-MP inference on Georgia Tech PACE ICE

## Research on CHGNet and MACE-MP

I added MACE-MP to my CHGNet setup so I could run both models on the same structures. In Assignment 5, I checked the adapters and compared them on 24 MPtrj structures and displaced silicon. In Assignment 6, I shortened one Si–Si bond, expanded the MPtrj comparison to 200 materials, and repeated the GPU timings in both model orders.

Both models finished all three experiments on ICE, and 19 tests passed. The silicon sweep has no DFT labels. Both checkpoints trained on MPtrj, so the 200-material results describe a sample from that archive. See [Results](RESEARCH_FINDINGS.md), [Assignment 5 baseline](EXPERIMENT_REPORT.md)

[Setup and Slurm commands](#set-up-the-environments) · [Predictions, logs, and checksums](evidence/ice-runs.zip)

## Where to look

| File | What it does |
|---|---|
| [`scripts/unified_inference.py`](scripts/unified_inference.py) | Loads both checkpoints and normalizes predictions |
| [`scripts/potential_comparison_inputs.py`](scripts/potential_comparison_inputs.py) | Builds the silicon sweep and the inputs for both models |
| [`scripts/make_subset.py`](scripts/make_subset.py) | Selects one MPtrj frame per material |
| [`scripts/potential_comparison_analysis.py`](scripts/potential_comparison_analysis.py) | Checks that predictions match the inputs, then writes tables and figures |
| [`jobs/`](jobs/) | Slurm scripts for data preparation, inference, and analysis |
| [`tests/`](tests/) | Tests for sampling, geometry, units, force metrics, and timing |

## Set up the environments

Run these commands from the research directory on ICE. I used Python 3.11, PyTorch 2.5.1 with CUDA 12.4, and the `coc-ice` QoS. If needed, load the Anaconda module first. Use the partitions and QoS assigned to you. The archive has the package lists from the completed jobs. [ICE run archive](evidence/ice-runs.zip)

```bash
conda env create -f environment.yml
conda activate chgnet-repro
CHGNET_PYTHON="$(command -v python)"
"$CHGNET_PYTHON" -m pip install -r requirements-analysis.txt
"$CHGNET_PYTHON" -m pip check
"$CHGNET_PYTHON" -m pytest -q tests

mkdir -p logs results inputs
MACE_ENV="$PWD/mace-env"
MACE_WEIGHTS="$PWD/weights/2023-12-03-mace-128-L1_epoch-199.model"
SETUP=$(sbatch --parsable -p coc-cpu --qos=coc-ice jobs/prepare_mace.sbatch \
  "$CHGNET_PYTHON" "$MACE_ENV" "$MACE_WEIGHTS")
SETUP=${SETUP%%;*}
sacct -j "$SETUP" -X -o JobID,State,ExitCode
```

Wait for setup to finish with exit code `0:0`. The setup job checks the MACE weights, and the GPU job checks both checkpoint hashes.

## Get the inputs

Extract the saved results for the pristine silicon structure and Assignment 5 timings. The ZIP also has the exact scripts from the ICE runs under `recorded-source/`.

```bash
sha256sum -c evidence/ice-runs.zip.sha256
unzip -n evidence/ice-runs.zip 'results/*'
```

I used Figshare MPtrj v2, file `41619375` (12.19 GB). Keep a copy on shared scratch. Its SHA-256 is `05a675acd4f17a1dadd8a4ea6ea79fe58d3ffb28ca20277383b8f990d4787cf6`. [MPtrj v2](https://doi.org/10.6084/m9.figshare.23713842.v2) · [Source manifest](docs/mptrj_source_manifest.json)

```bash
ARCHIVE=/absolute/shared/scratch/mptrj_source
"$CHGNET_PYTHON" scripts/download_mptrj.py --output "$ARCHIVE"

BASELINE=https://raw.githubusercontent.com/SreeDan/chgnet-ice-repro/3d4f1e1826cbb07277418da84742e1abdb1f6d1b
if [[ ! -f inputs/mptrj_subset.json ]]; then
  curl -fL "$BASELINE/inputs/mptrj_subset.json" -o inputs/mptrj_subset.json
fi
sha256sum -c inputs/mptrj_subset.sha256
```

The sampler picks the first eligible frame in frame-ID order for each material. It keeps frames with 2–64 atoms and energy, force, and stress labels, then takes the 200 lowest SHA-256 ranks of `42:<material_id>`. The data job checks that the first 24 records exactly match the original subset. The subset file hash can vary if you regenerate it with a manifest that has a different download path or timestamp.

## Submit the jobs

```bash
MACE_PYTHON="$MACE_ENV/bin/python"
DATA=$(sbatch --parsable -p coc-cpu --qos=coc-ice jobs/sample_mptrj.sbatch \
  "$CHGNET_PYTHON" "$ARCHIVE")
DATA=${DATA%%;*}
CORE=$(sbatch --parsable -p coc-gpu --qos=coc-ice --gres=gpu:rtx_6000:1 \
  jobs/compare_potentials.sbatch core "$CHGNET_PYTHON" "$MACE_PYTHON" "$MACE_WEIGHTS")
CORE=${CORE%%;*}
EXPANDED=$(sbatch --parsable -p coc-gpu --qos=coc-ice --gres=gpu:1 \
  --dependency="afterok:$DATA" --kill-on-invalid-dep=yes jobs/compare_potentials.sbatch \
  expanded "$CHGNET_PYTHON" "$MACE_PYTHON" "$MACE_WEIGHTS" \
  "results/potential-comparison/data-$DATA/mptrj-200.json")
EXPANDED=${EXPANDED%%;*}
ANALYSIS=$(sbatch --parsable -p coc-cpu --qos=coc-ice \
  --dependency="afterok:$DATA:$CORE:$EXPANDED" --kill-on-invalid-dep=yes \
  jobs/analyze_comparison.sbatch "$CHGNET_PYTHON" "$DATA" "$CORE" "$EXPANDED")
ANALYSIS=${ANALYSIS%%;*}
squeue -j "$DATA,$CORE,$EXPANDED,$ANALYSIS"
```

New results go under `results/potential-comparison/`, with stdout and stderr in `logs/`. Once the jobs finish, check that the allocations and steps completed. [Accounting from my runs](results/assignment-6/slurm_accounting.txt) · [Saved analysis](results/assignment-6/analysis-7644711/)

```bash
sacct -j "$DATA,$CORE,$EXPANDED,$ANALYSIS" -P \
  -o JobID,JobName,Partition,QOS,State,ExitCode,Elapsed,AllocTRES,MaxRSS,NodeList \
  > results/potential-comparison/slurm_accounting.txt
```

## Re-run the Assignment 5 baseline

Use the same environments and the historical smoke input from the pinned checkout above. Wait for the job to finish, then pass its run directory to the evaluator. [Baseline results](EXPERIMENT_REPORT.md)

```bash
mkdir -p results/slurm-6150476
if [[ ! -f results/slurm-6150476/smoke_predictions.json ]]; then
  curl -fL "$BASELINE/results/slurm-6150476/smoke_predictions.json" \
    -o results/slurm-6150476/smoke_predictions.json
fi
GPU=$(sbatch --parsable -p coc-gpu --qos=coc-ice --gres=gpu:rtx_6000:1 \
  jobs/unified_gpu.sbatch "$CHGNET_PYTHON" "$MACE_ENV/bin/python" "$MACE_WEIGHTS")
GPU=${GPU%%;*}
sacct -j "$GPU" -X -o JobID,State,ExitCode
# After the job completes
"$CHGNET_PYTHON" scripts/unified_evaluate.py --run "results/unified-$GPU" \
  --subset inputs/mptrj_subset.json
```

## For the next run

Start with the original 24 frames when changing a checkpoint, adapter, or sampler. Keep each run in its own directory and save the commands, package versions, checksums, predictions, and Slurm accounting. For the scientific follow-up, see [what I would run next](RESEARCH_FINDINGS.md#what-id-run-next).
