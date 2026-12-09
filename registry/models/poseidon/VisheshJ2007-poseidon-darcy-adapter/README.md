# Poseidon-T (scOT) 2D Darcy Flow Cross-Domain Adapter

## Research Objective
Evaluate how pretrained fluid-dynamics foundation model camlab-ethz/Poseidon-T (~20.8M params, scOT architecture) adapts to steady-state 2D Darcy Flow ([B, 1, 16, 16] permeability grids) compared against our task-specific FNO baseline (PR #51, 0.0777 mean relative L2 error).

## Adapter Modes (adapt_darcy_poseidon.py)
1. **zero_pad:** Bilinearly upsamples [B, 1, 16, 16] to [B, 1, 128, 128] and places scalar permeability into channel 0 of a zero-filled [B, 4, 128, 128] tensor (time = 1.0).
2. **repeat:** Replicates the upsampled 128x128 field across all 4 input channels ([B, 4, 128, 128]).
3. **head_adapt_1ch:** Modifies ScOTConfig (num_channels=1, num_out_channels=1), reloads camlab-ethz/Poseidon-T with ignore_mismatched_sizes=True to reinitialize ScOTPatchEmbeddings and ScOTPatchRecovery while preserving the pretrained backbone, and runs short-horizon fine-tuning.

## Environment & Execution (PACE ICE)
- Conda environment: ~/scratch/conda-envs/poseidon-poc (Python 3.10, torch==2.0.1, transformers==4.29.2, numpy==1.26.4, editable camlab-ethz/poseidon via flit_core).
- Run GPU SLURM batch job: sbatch run_poseidon_darcy.slurm
- Run directly: python adapt_darcy_poseidon.py --num-samples 8 --finetune-steps 20

## Results & Limitations
- CPU verification (login-ice-gnr-2): Model load 157.15s; forward pass 660.30s (zero_pad) and 621.00s (repeat).
- GPU benchmark artifact saved in results/poseidon_darcy_metrics.json.
- Zero-shot channel padding/replication satisfies ScOT tensor shapes without numerical instability, but suffers covariate shift between scalar permeability and 4-channel fluid states. Surgical head replacement (ignore_mismatched_sizes=True) enables native 1-channel fine-tuning on GPU.
