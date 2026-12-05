#!/bin/bash
# Runs the Clay vs. SatMAE comparison on PACE ICE. From this folder:
#
#   bash run_all.sh        everything: jobs 1-6
#   bash run_all.sh 5      only the follow-up experiments (jobs 5-6), reusing
#                          the data and features that jobs 1-4 left on scratch
#
# 1. Checks that the Clay recipe's setup (environment, checkpoint) exists for
#    this CLAY_WORKDIR; if not, submits that recipe's jobs 1-2 first.
# 2. Asks Slurm when an L40S, A100 or V100 would start (sbatch --test-only)
#    and uses the earliest for the GPU jobs. Set POC_GPU=l40s (or a100, v100)
#    to choose yourself.
# 3. Submits the jobs as a dependency chain and returns. Results arrive in
#    results/: about 1 hour of job time for jobs 1-6 and about 20 minutes for
#    jobs 5-6 in the reference runs, plus any wait in the queue.
#
# Different Slurm account or partitions: the same variables as the Clay recipe
# (SBATCH_ACCOUNT, SBATCH_QOS, CLAY_CPU_PARTITION, CLAY_GPU_PARTITION).

set -euo pipefail
if [[ ! -f config.sh || ! -d jobs ]]; then echo "ERROR: run this from its own folder." >&2; exit 1; fi
start="${1:-1}"
if [[ $start != 1 && $start != 5 ]]; then echo "usage: bash run_all.sh [5]" >&2; exit 1; fi
# shellcheck source=config.sh
source config.sh
mkdir -p "$RESULTS/logs"
export CLAY_WORKDIR

submit() {  # submit <job script> [extra sbatch options...]; prints the job ID
    local script="$1"; shift
    clay_sbatch_opts "$script"
    sbatch --parsable ${CLAY_SBATCH_OPTS[@]+"${CLAY_SBATCH_OPTS[@]}"} "$@" "$script"
}

echo "== Clay setup in $CLAY_WORKDIR"
build="" download=""
if poc_clay_ready; then
    echo "   environment and checkpoint present: reused"
elif [[ $start == 5 ]]; then
    echo "ERROR: no complete Clay setup in $CLAY_WORKDIR. Run everything instead: bash run_all.sh" >&2
    exit 1
else
    echo "   missing: submitting the Clay recipe's setup jobs (environment, downloads)"
    build=$(cd "$INFER_DIR" && submit scripts/clay_build_env.sbatch)
    download=$(cd "$INFER_DIR" && submit scripts/clay_download.sbatch --dependency=afterok:"$build")
    echo "   clay-build-env $build, clay-download $download (logs in $INFER_DIR/benchmarks/logs/)"
fi

if [[ $start == 5 ]]; then
    echo "== Outputs of jobs 1-4 on scratch"
    for f in "$POC_DATA/packed/meta.json" "$POC_DATA/packed/pixels.npy" "$EUROSAT_TIF_DIR" \
             "$POC_EMB/clay.npz" "$POC_EMB/satmae.npz"; do
        if [[ ! -e "$f" ]]; then
            echo "ERROR: missing $f (scratch may have been cleaned). Run everything instead: bash run_all.sh" >&2
            exit 1
        fi
        echo "   found $f"
    done
fi

gpu_job=jobs/3_extract_features.sbatch
if [[ $start == 5 ]]; then gpu_job=jobs/5_clay_location.sbatch; fi
echo "== GPU for the GPU jobs"
part="${CLAY_GPU_PARTITION:-coc-gpu}"
if [[ -n "${POC_GPU:-}" ]]; then
    gpu="$POC_GPU"
    echo "   gpu:$gpu:1 (chosen with POC_GPU)"
else
    gpu="" best=""
    for g in l40s a100 v100; do
        when=$(sbatch --test-only -p "$part" --gres="gpu:$g:1" "$gpu_job" 2>&1 |
               grep -oE 'to start at [0-9T:-]+' | awk '{print $4}' || true)
        if [[ -n "$when" ]]; then
            echo "   gpu:$g:1 estimated start $when"
            if [[ -z "$best" || "$when" < "$best" ]]; then best="$when"; gpu="$g"; fi
        else
            echo "   gpu:$g:1 not available in $part"
        fi
    done
    [[ -n "$gpu" ]] || { echo "ERROR: no GPU type accepted in $part; set POC_GPU and CLAY_GPU_PARTITION" >&2; exit 1; }
    echo "   using gpu:$gpu:1"
fi

if [[ $start == 1 ]]; then
    prep=$(submit jobs/1_prepare_data.sbatch ${build:+--dependency=afterok:$build})
    setup=$(submit jobs/2_setup_satmae.sbatch)
    feat=$(sbatch --parsable -p "$part" --gres="gpu:$gpu:1" \
           --dependency=afterok:"$prep":"$setup"${download:+:$download} jobs/3_extract_features.sbatch)
    probe=$(submit jobs/4_linear_probe.sbatch --dependency=afterok:"$feat")
    location=$(sbatch --parsable -p "$part" --gres="gpu:$gpu:1" \
               --dependency=afterok:"$prep"${download:+:$download} jobs/5_clay_location.sbatch)
    followup=$(submit jobs/6_followup_probes.sbatch --dependency=afterok:"$probe":"$location")
    jobs_line="prepare=$prep setup_satmae=$setup extract_features=$feat linear_probe=$probe"
else
    location=$(sbatch --parsable -p "$part" --gres="gpu:$gpu:1" jobs/5_clay_location.sbatch)
    followup=$(submit jobs/6_followup_probes.sbatch --dependency=afterok:"$location")
    jobs_line="jobs 1-4: outputs on scratch reused"
fi

record="$RESULTS/logs/run_all-$(date +%Y%m%dT%H%M%S).txt"
{
    echo "submitted $(date -Is) by $USER from $(hostname): bash run_all.sh${1:+ $1}"
    poc_code_version
    echo "CLAY_WORKDIR $CLAY_WORKDIR"
    echo "clay setup jobs: ${build:-reused} ${download:-}"
    echo "$jobs_line clay_location=$location (gpu:$gpu:1, $part) followup_probes=$followup"
} | tee "$record"
echo
echo "Watch:    squeue -u \$USER"
echo "Logs:     $RESULTS/logs/"
if [[ $start == 1 ]]; then echo "Result:   $RESULTS/results_table.md (after job $probe)"; fi
echo "Results:  $RESULTS/label_efficiency.md and $RESULTS/location.md (after job $followup)"
