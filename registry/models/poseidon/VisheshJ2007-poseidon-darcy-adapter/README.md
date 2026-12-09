# Poseidon-T (scOT) 2D Darcy Flow Cross-Domain Adapter

## Overview
Evaluates pretrained fluid-dynamics foundation model camlab-ethz/Poseidon-T (~20.8M params, scOT architecture) on steady-state 2D Darcy Flow ([B, 1, 16, 16]) compared against our FNO baseline (PR #51, 0.0777 relative L2 error).

## Adapter Modes (adapt_darcy_poseidon.py)
1. zero_pad: Bilinearly upsamples [B, 1, 16, 16] to [B, 1, 128, 128] and places scalar permeability into channel 0 of a zero-filled [B, 4, 128, 128] tensor (time = 1.0).
2. repeat: Replicates the upsampled 128x128 field across all 4 input channels.
3. head_adapt_1ch: Modifies ScOTConfig (num_channels=1, num_out_channels=1), reloads camlab-ethz/Poseidon-T with ignore_mismatched_sizes=True, and evaluates 1-channel inference.

## Execution (PACE ICE)
- SLURM GPU batch: sbatch run_poseidon_darcy.slurm
- Metrics artifact: results/poseidon_darcy_metrics.json
