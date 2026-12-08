# Poseidon-T fine-tuning for ERT

This example adapts the pretrained Poseidon-T scientific foundation model
to electrostatic resistive tomography (ERT) fields on a rectangular 40x100 grid.

## Status

- Rectangular-grid architecture adaptation: implemented.
- Pretrained checkpoint compatibility: checked; four expected tensor shape
  mismatches correspond to adapting four input channels to two and four output
  channels to one.
- CPU forward/backward smoke test: passed.
- Full GPU training: pending.
- Comparative Poseidon-versus-FNO test metrics: not yet available.

Do not interpret the smoke test as a completed training experiment.

## Data

Place `evalV.mat` and `testV.mat` under:

    ~/scratch/FNO_ERT/data/

Each file contains `coeff`, `II`, and `sol` fields. The loader reads these
HDF5-backed MATLAB files and converts them to float32 tensors.

The model inputs are:

1. normalized current injection field (`II`)
2. normalized reciprocal conductivity coefficient (`1 / coeff`)

The target is the normalized electric potential (`sol`).

The evaluation set contains 1001 samples. A fixed seed of zero and a
10% validation fraction produce 901 training and 100 validation samples.
The separate test set contains 1001 samples. Normalization statistics are
fitted on training samples only.

## Environment

The original experiment was developed with Python 3.10 and PyTorch 2.0.1.
Install the Python dependencies:

    python -m pip install torch==2.0.1 transformers==4.29.2 \
      accelerate==0.31.0 h5py numpy matplotlib pyyaml

Clone the upstream Poseidon repository into this example directory:

    git clone https://github.com/camlab-ethz/Poseidon.git poseidon-upstream

The experiment script imports `scOT.model` from `poseidon-upstream`.
Apply the rectangular-grid ERT adaptation to the upstream `scOT/model.py`
before running. The adaptation and exact upstream revision used in the
research experiment are documented in the accompanying research report.

Download access to `camlab-ethz/Poseidon-T` is required for the pretrained
checkpoint.

## Run

From this directory:

    export HF_HOME="$HOME/scratch/hf-cache"
    export HF_HUB_DISABLE_TELEMETRY=1
    export WANDB_MODE=disabled

CPU smoke test:

    python scripts/poseidon_ert.py --smoke --batch-size 1 --workers 0

Training:

    python scripts/poseidon_ert.py --epochs 20 --batch-size 4 \
      --lr 5e-5 --workers 2

A Slurm example is provided in `poseidon_train.sbatch`. Adjust the partition,
GPU request, memory, and wall time for the target cluster.

## Outputs

Results are written to `outputs/poseidon_ert/`, including the selected model,
training history, test metrics, predictions, and preprocessing statistics.

Record the GPU type, software versions, elapsed runtime, peak memory, and
test metrics before adding a benchmark result to the Foundry benchmark registry.

## Reproducibility and limitations

The split seed is zero. The model is initialized from the pretrained
Poseidon-T checkpoint, with the input and output projections adapted to the
ERT channel counts. The rectangular-grid changes are necessary because the
original architecture assumes square spatial dimensions in several stages.

The GPU training experiment has not yet completed. No Poseidon accuracy,
runtime, or memory benchmark is claimed here.
