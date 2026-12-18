#!/bin/bash
# Assignment 6 follow-up experiments: 16 runs in ONE job (data loaded once, results saved after every run).
# Run from the repo root:  bash jobs/submit_a6.sh
# Expected wall time: roughly 1 to 1.5 hours on a V100 (the A5 suite of 7 runs took 31 minutes).
# -C 'cuda12|cuda13' keeps the job off AMD nodes (see the troubleshooting log in the README).
mkdir -p logs
sbatch -J poc-a6 -o logs/poc-a6-%j.out -t 4:00:00 -C 'cuda12|cuda13' jobs/poc.sbatch \
  --suite --suite_set a6 --epochs 40 --drag --cpu_time --out_dir results_a6
