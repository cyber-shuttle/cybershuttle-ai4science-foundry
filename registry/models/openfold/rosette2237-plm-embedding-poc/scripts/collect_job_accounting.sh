#!/bin/bash
# Export Slurm accounting (sacct) for every job listed in results/slurm_jobs.tsv to results/job_accounting.tsv:
# state, exit code, submit/start/end times (queue wait), elapsed time, time limit, node and allocated GPU type.
# - Runs on a login node in seconds; sacct keeps records for a limited time, so run it soon after the jobs.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): bash scripts/collect_job_accounting.sh
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v sacct >/dev/null || { echo "sacct not found: run this on the Slurm cluster" >&2; exit 1; }
JOBS=$(awk -F'\t' 'NR > 1 {printf "%s%s", sep, $1; sep=","}' results/slurm_jobs.tsv)
FIELDS=JobID,JobName,Partition,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList,AllocTRES
sacct -X -P --delimiter=$'\t' -j "$JOBS" --format=$FIELDS > results/job_accounting.tsv
[ "$(wc -l < results/job_accounting.tsv)" -gt 1 ] || { echo "sacct returned no records for $JOBS" >&2; exit 1; }
echo "results/job_accounting.tsv: $(($(wc -l < results/job_accounting.tsv) - 1)) job records"
