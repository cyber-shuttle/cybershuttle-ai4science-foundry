# PoC settings; sourced by every script in this directory. Run scripts and sbatch from the PoC directory
# (registry/models/openfold/rosette2237-plm-embedding-poc), because Slurm writes logs relative to it.
# Reuses the inference recipe's (PR #44) conda env, OpenFold clone, weights, staged CAMEO inputs and scoring code.

POC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export POC_DIR
export RECIPE_DIR=${RECIPE_DIR:-$(cd "$POC_DIR/../rosette2237-cameo-inference" 2>/dev/null && pwd)}
if [ -z "$RECIPE_DIR" ] || [ ! -f "$RECIPE_DIR/scripts/config.sh" ]; then
    echo "config.sh: the OpenFold inference recipe (PR #44) was not found next to this PoC." >&2
    echo "  Expected registry/models/openfold/rosette2237-cameo-inference/; set RECIPE_DIR if it lives elsewhere." >&2
    return 1 2>/dev/null || exit 1
fi
source "$RECIPE_DIR/scripts/config.sh"   # OF_ROOT, OF_ENV, OF_REPO, OF_PARAMS, OF_DATA, OF_RUNS, MAX_TEMPLATE_DATE, activate_env

# Large files live under POC_ROOT (scratch, outside git). Each location can be overridden, which the
# verification jobs use to re-run a step into a separate directory without touching the original outputs.
export POC_ROOT=${POC_ROOT:-$OF_ROOT/plm-poc}
export POC_PYLIB=${POC_PYLIB:-$POC_ROOT/pylib}       # fair-esm + matplotlib (hash-pinned wheels, pip --target)
export POC_WEIGHTS=${POC_WEIGHTS:-$POC_ROOT/weights} # ESM checkpoints + OpenFold SoloSeq params
export POC_DATA=${POC_DATA:-$POC_ROOT/data}          # fasta/, msa_depth/, emb/, emb_raw/, adapter/
export POC_RUNS=${POC_RUNS:-$POC_ROOT/runs}          # one OpenFold output directory per arm
export POC_RESULTS=${POC_RESULTS:-$POC_DIR/results}  # small outputs committed to git (metrics, summaries, figures)
export SOLOSEQ_TRAIN_CUTOFF=2021-08-18               # latest PDB release in SoloSeq's training embeddings
case ":${PYTHONPATH:-}:" in
    *":$POC_PYLIB:"*) ;;
    *) export PYTHONPATH=$POC_PYLIB${PYTHONPATH:+:$PYTHONPATH} ;;
esac
export MPLCONFIGDIR=$POC_ROOT/cache/matplotlib
export PYTHONDONTWRITEBYTECODE=1                     # keep both recipe directories free of __pycache__

die() { echo "ERROR: $*" >&2; exit 1; }

require() {  # require <path>...: stop with a clear message when a prerequisite is missing
    local p
    for p in "$@"; do
        [ -e "$p" ] || die "missing $p (see README.md, 'Reproduce')"
    done
}

code_hash() {  # sha256 over the code and configuration (config/, scripts/, tests/), independent of git state
    (cd "$POC_DIR" && find config scripts tests -type f \( -name '*.py' -o -name '*.sh' -o -name '*.tsv' \) | LC_ALL=C sort \
        | xargs sha256sum | sha256sum | cut -c1-16)
}

provenance() {  # one line per job: where it ran and which version of this directory produced it
    local commit dirty
    commit=$(git -C "$POC_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)
    dirty=$(git -C "$POC_DIR" status --porcelain -- . 2>/dev/null | grep -q . && echo "+uncommitted" || true)
    echo "provenance: host=$(hostname -s) date=$(date -Is) poc_commit=$commit$dirty code_sha256=$(code_hash)" \
         "job=${SLURM_JOB_ID:-none} POC_DATA=$POC_DATA POC_RUNS=$POC_RUNS POC_RESULTS=$POC_RESULTS"
}
