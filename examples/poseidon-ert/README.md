# Poseidon-T fine-tuning for ERT

This example adapts the pretrained Poseidon-T model to the forward
electrostatic resistive tomography (ERT) solution-learning task on a
rectangular 40x100 grid.

## Task

The model learns the forward mapping

    (II, 1 / coeff) -> sol

where `II` is the current injection field, `coeff` is the conductivity
coefficient, and `sol` is the electric potential. The two input channels are
normalized `II` and normalized reciprocal conductivity; the target is
normalized potential. This is not inverse conductivity reconstruction.

The evaluation data contains 1001 samples. The separate test file contains
another 1001 samples. Inputs and targets are represented as tensors with
shapes `(N, 2, 40, 100)` and `(N, 1, 40, 100)`, respectively.

## Data

Place `evalV.mat` and `testV.mat` in:

    ~/scratch/FNO_ERT/data/

Each file must contain `coeff`, `II`, and `sol` fields in the HDF5-backed
MATLAB format read by `h5py`.

The script fits spatial normalization statistics using training samples only
and reuses those statistics for validation and test data. Normalization is
`(x - mean_train) / (std_train + 1e-5)`.

## Model and upstream provenance

The adapted model implementation is included in `patches/scOT/model.py`.
It is based on the Poseidon upstream revision recorded in `UPSTREAM_COMMIT`.
The script imports this local adaptation directly; a separate upstream
repository checkout is not required.

The pretrained checkpoint is `camlab-ethz/Poseidon-T` and is loaded through
the Hugging Face model hub. Access to the checkpoint is required.

The adaptation supports the rectangular 40x100 input, including
rectangular patch-grid handling, hierarchical feature resolutions, and
window-attention padding. The model uses two input channels and one output
channel. Four pretrained checkpoint tensors have expected shape mismatches
because the pretrained input/output projections have different channel
counts; 840 of 844 checkpoint tensors match exactly, with no missing or
unexpected tensors.

## Environment

The experiments used Python 3.10, PyTorch 2.0.1+cu118,
Transformers 4.29.2, Accelerate 0.31.0, and h5py.

Install the required packages in a compatible Python environment:

    python -m pip install torch==2.0.1 transformers==4.29.2 \
      accelerate==0.31.0 h5py numpy matplotlib pyyaml

Set the Hugging Face cache and disable external experiment logging if desired:

    export HF_HOME="$HOME/scratch/hf-cache"
    export HF_HUB_DISABLE_TELEMETRY=1
    export WANDB_MODE=disabled

## Running

Run commands from this directory.

CPU forward/backward smoke test:

    python scripts/poseidon_ert.py --smoke --batch-size 1 --workers 0

Sample-level random validation split:

    python scripts/poseidon_ert.py --split random --epochs 20 \
      --batch-size 4 --lr 5e-5 --workers 2

Coefficient-grouped validation split:

    python scripts/poseidon_ert.py --split grouped --epochs 20 \
      --batch-size 4 --lr 5e-5 --workers 2

The random split uses seed 0 to shuffle individual samples, producing 901
training and 100 validation samples. It allows samples with the same
coefficient field to occur in both partitions.

The grouped split hashes coefficient fields and assigns all samples from a
given field to one partition. With 31 unique coefficient fields, seed 0 holds
out 3 fields, producing 902 training and 99 validation samples. This tests
validation on coefficient fields not represented in training.

Both strategies evaluate on the separate 1001-sample test set. The default
output directories are `outputs/poseidon_ert/` for random and
`outputs/poseidon_ert_grouped/` for grouped. Use `--output-dir` to override
the destination.

A Slurm launcher is provided in `poseidon_train.sbatch`. Adjust its resource
requests and environment setup for the target cluster.

## Experimental results

Both recorded runs used 20 epochs, batch size 4, learning rate 5e-5, and a
V100 GPU. The result JSON files are included under `results/`. The table
reports relative L2 error, defined per sample as
`||prediction - target||_2 / ||target||_2`.

| Validation split | Train / validation | Best validation epoch | Best validation relative L2 mean | Test relative L2 mean | Test median | Test p95 | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 901 / 100 | 19 | 19.51% | 36.62% | 31.00% | 76.06% | 1166.5 s |
| Coefficient-grouped | 902 / 99 | 13 | 55.88% | 39.34% | 34.01% | 80.83% | 1180.9 s |

The random-split test normalized MSE was 0.13020; the grouped-split test
normalized MSE was 0.14292. The separate test set contains coefficient
fields not present in the evaluation/training file.

These are two completed experiments using different validation partition
strategies. They are not a controlled comparison of the effect of the split
alone: training/validation allocations and selected checkpoints differ.
The grouped validation error is substantially higher, consistent with the
greater difficulty of validation on held-out coefficient fields.

The test metrics are preliminary results from 20-epoch fine-tuning runs.
They do not establish that Poseidon outperforms the FNO baseline. A valid
cross-model comparison requires matched preprocessing, partitions,
optimization budgets, and evaluation procedures.

## Outputs and reproducibility

Each run writes its configuration, preprocessing statistics, training
history, selected checkpoint, validation metrics, test metrics, and test
predictions to its output directory. The compact JSON summaries for the
reported experiments are versioned under `results/`; large checkpoints and
prediction arrays are not included in this example.

The seed is 0. Record the GPU type, software versions, elapsed runtime, and
exact command when running a new experiment.
