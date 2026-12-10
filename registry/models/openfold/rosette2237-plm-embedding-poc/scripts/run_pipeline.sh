#!/bin/bash
# Submit the whole PoC as a chain of Slurm jobs with dependencies (setup -> arms/embeddings -> scoring).
# - Prints each job id and appends them to $POC_ROOT/submissions.txt; add them to results/slurm_jobs.tsv and run
#   scripts/collect_job_accounting.sh when the jobs have finished.
# - --dry-run prints the sbatch commands without submitting. --skip-setup starts from existing inputs.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): bash scripts/run_pipeline.sh [--dry-run] [--skip-setup]
#
#   setup_poc.sh ──┬── run_arm.sh 0-9 (MSA arms) ─────────────────────┬── check_rng_order.sh
#                  └── embed_and_fit.sh ──┬── run_arm.sh 10-17 (SoloSeq)┤
#                                         └── fit_mlp_adapter.sh ── run_arm.sh 18
#                                                                      └── score_and_analyze.sh (after all arms)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DRY=0 SETUP=1
for a in "$@"; do
    case $a in
        --dry-run) DRY=1 ;;
        --skip-setup) SETUP=0 ;;
        *) echo "unknown option $a" >&2; exit 2 ;;
    esac
done
source scripts/config.sh
mkdir -p results/logs results/logs/verification "$POC_ROOT"
submit() {  # submit <name> [sbatch args...]: echo the job id (a placeholder in --dry-run mode)
    local name=$1; shift
    if [ $DRY = 1 ]; then
        echo "sbatch --parsable $*" >&2
        echo "<$name>"
    else
        local id; id=$(sbatch --parsable "$@")
        echo "$name=$id" >&2
        echo "$id"
    fi
}
after() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }

setup=""
[ $SETUP = 1 ] && setup=$(submit setup scripts/setup_poc.sh)
msa=$(submit msa_arms $(after "$setup") --array=0-9 scripts/run_arm.sh)
emb=$(submit embed $(after "$setup") scripts/embed_and_fit.sh)
solo=$(submit soloseq_arms --dependency=afterok:$emb --array=10-17 scripts/run_arm.sh)
mlp=$(submit mlp_adapter --dependency=afterok:$emb scripts/fit_mlp_adapter.sh)
t18=$(submit soloseq_mlp_arm --dependency=afterok:$mlp --array=18 scripts/run_arm.sh)
rng=$(submit rng_check --dependency=afterok:$msa scripts/check_rng_order.sh)
score=$(submit score_and_analyze --dependency=afterany:$msa:$solo:$t18 scripts/score_and_analyze.sh)
echo "Leakage check (network, login node): source scripts/config.sh && activate_env && python scripts/check_soloseq_leakage.py" >&2
if [ $DRY = 0 ]; then
    echo "$(date -Is) setup=$setup msa_arms=$msa embed=$emb soloseq_arms=$solo mlp_adapter=$mlp soloseq_mlp_arm=$t18" \
         "rng_check=$rng score_and_analyze=$score" >> "$POC_ROOT/submissions.txt"
fi
