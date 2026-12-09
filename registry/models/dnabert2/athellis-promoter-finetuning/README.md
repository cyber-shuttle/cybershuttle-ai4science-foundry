
# DNABERT-2 Fine-Tuning on PACE ICE

## Research Objective

This experiment extends the existing CyberShuttle DNABERT-2
inference workflow to support supervised fine-tuning for DNA
promoter classification.

The objective is to investigate how learning rate and training
duration affect classification performance.

## Dataset

Dataset: Genome Understanding Evaluation (GUE), version 2
Task: prom/prom_300_all

- Training: 47,356 sequences
- Validation: 5,920 sequences
- Test: 5,920 sequences
- Labels: 0 (non-promoter), 1 (promoter)

Download GUE from the official DNABERT-2 repository:
https://github.com/MAGICS-LAB/DNABERT_2

Extract the dataset into `GUE/`.

## Environment

Experiments were executed on Georgia Tech's PACE ICE cluster
using NVIDIA V100 GPUs. Five-step smoke tests also succeeded
on NVIDIA A100 hardware.

The working environment used Python 3.10, PyTorch 1.13.1+cu117,
Transformers 4.29.2, and Accelerate 0.20.3.

The fine-tuning implementation is based on the official
DNABERT-2 `finetune/train.py` script.

Create a Python 3.10 environment with the following versions used
in the experiments:

- PyTorch 1.13.1+cu117
- Transformers 4.29.2
- Accelerate 0.20.3
- Hugging Face Datasets, pandas, and scikit-learn

DNABERT-2 may require additional dependencies from its official
repository: https://github.com/MAGICS-LAB/DNABERT_2

Set `DNABERT2_PYTHON` to the absolute path of the Python executable
in your environment before submitting Slurm jobs:

```bash
export DNABERT2_PYTHON=/path/to/your/environment/bin/python
```

The Slurm scripts default to `$HOME/scratch/dnabert2/.conda-env/bin/python`
when this variable is not provided. Adjust the Slurm account, partition,
and GPU requests for your cluster.

Submit all jobs from this recipe directory. The GUE dataset should be
extracted so that `GUE/prom/prom_300_all/train.csv`, `dev.csv`, and
`test.csv` are available.

For final held-out test evaluation, first run
`train_v100_full_epoch.sbatch`. This generates the fine-tuned model in
`trial-full-epoch/`, which `evaluate_test.py` loads. Model checkpoints
are not included in GitHub and must be generated locally.

## Running the Experiments

From this recipe directory, activate the documented
DNABERT-2 environment and ensure the GUE dataset is extracted.

Submit the training experiments:

```bash
sbatch smoke_test_v100.sbatch
sbatch train_v100.sbatch
sbatch train_v100_lr1e5.sbatch
sbatch train_v100_1000.sbatch
sbatch train_v100_full_epoch.sbatch
```

Each script runs independently and saves its results in a
separate output directory.

The full-epoch experiment uses a learning rate of 3e-5,
batch size 4, FP16 training, and validation every 2,000 steps.
The best checkpoint is selected by validation MCC.

After full-epoch training, run the final test evaluation:

```bash
sbatch evaluate_test.sbatch
```

This loads the saved fine-tuned model and evaluates it on
the held-out test dataset without additional training.

Slurm account, partition, QoS, and GPU requests may need to
be adapted for other users.

## Experimental Results

| Experiment | Steps | Validation Accuracy | MCC |
|---|---:|---:|---:|
| Learning rate 1e-5 | 100 | 75.93% | 0.5481 |
| Learning rate 3e-5 | 100 | 85.54% | 0.7117 |
| Learning rate 3e-5 | 1,000 | 91.22% | 0.8257 |
| Learning rate 3e-5 | 11,839 | 92.77% | 0.8561 |

The full-epoch experiment completed successfully as Slurm
job 7244491. The best validation checkpoint was step 10,000.

Final held-out test results:

- Accuracy: 91.28%
- F1: 0.9128
- MCC: 0.8260
- Precision: 0.9131
- Recall: 0.9129

Test evaluation completed successfully as Slurm job 7244785.

## Evidence

- `logs/`: Slurm training and evaluation logs
- `evidence/test_results.json`: Final test metrics
- `train.py`: Fine-tuning implementation
- `evaluate_test.py`: Held-out test evaluation
- `*.sbatch`: Reproducible GPU job configurations

The GUE dataset, model caches, and large trained checkpoints
are excluded from GitHub.

## Observations and Limitations

Increasing training duration generally improved validation
accuracy. At 100 steps, the learning rate of 3e-5 outperformed
1e-5, although this comparison does not establish which rate
would perform better with longer training.

The final test accuracy was slightly lower than the best
validation accuracy. These results are specific to the chosen
GUE task and training configuration.

Future work could investigate additional learning rates, random seeds, training epochs, and GPU efficiency. Since five-step smoke tests succeeded on both NVIDIA V100 and A100 GPUs, a future experiment could compare their training speed and resource utilization over longer runs.




## Baseline Comparison

### Research Objective

Investigate whether fine-tuned DNABERT-2 outperforms a simpler DNA classifier and how training-data availability affects baseline performance.

### Implementation

Implemented a 4-mer logistic regression baseline (`baseline_kmer.py`) using the GUE `prom_300_all` dataset.

- DNA sequences represented using 256 possible character-level 4-mer count features.
- Logistic regression classifier trained with scikit-learn.
- Evaluated training subsets of 10%, 25%, and 100%.
- Used random seed 42 and the same validation and test splits as DNABERT-2.
- Measured accuracy, macro F1, MCC, precision, and recall.

### Experimental Results

| Training Data | Samples | Validation Accuracy | MCC |
|---|---:|---:|---:|
| 10% | 4,735 | 85.63% | 0.7125 |
| 25% | 11,839 | 86.71% | 0.7341 |
| 100% | 47,356 | 87.30% | 0.7460 |

**Held-out test comparison:**

| Model | Test Accuracy | F1 | MCC |
|---|---:|---:|---:|
| Fine-tuned DNABERT-2 | 91.28% | 0.9128 | 0.8260 |
| 4-mer logistic regression | 86.30% | 0.8630 | 0.7260 |

DNABERT-2 achieved 4.98 percentage points higher test accuracy than the baseline.

### Reproduction

From this recipe directory, with the GUE dataset downloaded and Python dependencies installed:

```bash
sbatch baseline_kmer.sbatch
```

The job uses the `coc-cpu` partition, two CPU cores, and 8 GB of memory. Adjust the Slurm account, partition, and QoS for other environments.

The baseline requires Python, pandas, and scikit-learn. It reads `GUE/prom/prom_300_all/{train,dev,test}.csv`.

### Execution Evidence

- `baseline_kmer.py` – Baseline implementation
- `baseline_kmer.sbatch` – CPU execution configuration
- `evidence/baseline_results.json` – Data-fraction experiments and test metrics
- `evidence/model_comparison.json` – DNABERT-2 versus baseline
- `logs/baseline-7646465.out` – Successful execution log
- `logs/baseline-7646465.err` – Error log (empty)

Slurm job `7646465` completed successfully with exit code `0:0`.

### Limitations & Future Work

The comparison uses one dataset, one random seed, and one baseline architecture. Although DNABERT-2 outperformed the baseline, the difference cannot be attributed solely to pretraining because the models also differ in architecture and optimization.

The smaller training subsets were tested only with the baseline, not DNABERT-2. Future work could compare both models under identical data constraints, investigate HyenaDNA, and evaluate additional genomic classification tasks.