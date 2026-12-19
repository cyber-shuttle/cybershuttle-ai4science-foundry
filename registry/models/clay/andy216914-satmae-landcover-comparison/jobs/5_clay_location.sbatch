#!/bin/bash
#SBATCH --job-name=poc-clay-location
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err
#
# Job 5 (GPU): Clay's features again, now with a location input. First reads
# where every image was taken from its GeoTIFF (CPU, a few minutes), then runs
# Clay twice: with each image's own location, and with the locations shuffled
# among the images (the control). Needs job 1 (packed data, unpacked GeoTIFFs)
# and the Clay setup. run_all.sh may replace the GPU type.

set -euo pipefail
trap 'echo "== $SLURM_JOB_NAME FAILED at line $LINENO (exit $?)  $(date -Is)" >&2' ERR
: "${SLURM_SUBMIT_DIR:?Submit with sbatch from this folder (run_all.sh does).}"
cd "$SLURM_SUBMIT_DIR"
# shellcheck source=../config.sh
source config.sh
clay_make_dirs
echo "== $SLURM_JOB_NAME  job=$SLURM_JOB_ID  node=$(hostname)  start=$(date -Is)"
echo "== $(poc_code_version)"
for f in "$POC_DATA/packed/meta.json" "$POC_DATA/packed/pixels.npy"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f. Run: sbatch jobs/1_prepare_data.sbatch" >&2; exit 1; }
done
echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

clay_activate
export HF_HUB_OFFLINE=1
python "$INFER_DIR/scripts/clay_check_env.py" --lock "$INFER_DIR/scripts/clay_requirements.txt" --teacher "$CLAY_TEACHER"

echo "== Location of every image"
python scripts/locate_eurosat.py --tif-dir "$EUROSAT_TIF_DIR" --data "$POC_DATA/packed" --results "$RESULTS"

for mode in real shuffled; do
    if [[ $mode == real ]]; then name=clay_location; else name=clay_location_shuffled; fi
    echo "== Clay v1.5, location input: $mode"
    python scripts/embed_clay.py --data "$POC_DATA/packed" --checkpoint "$CLAY_WEIGHTS/clay-v1.5.ckpt" \
        --metadata "$CLAY_REPO/configs/metadata.yaml" --latlon "$mode" --locations "$POC_DATA/packed/locations.npz" \
        --out "$POC_EMB/$name.npz"
    cp "$POC_EMB/$name.json" "$RESULTS/${name}_features_run.json"
done

echo "== Slurm accounting"
sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Partition,AllocTRES%40,State,Elapsed,MaxRSS
echo "== CLAY LOCATION COMPLETED  end=$(date -Is)"
