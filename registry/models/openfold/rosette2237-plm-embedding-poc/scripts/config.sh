# PoC settings; sourced by every script in this directory (run them from the directory above scripts/).
# Reuses the inference recipe's conda env, OpenFold clone, weights and staged CAMEO inputs.
source ../rosette2237-cameo-inference/scripts/config.sh   # OF_ROOT, OF_ENV, OF_REPO, OF_PARAMS, OF_DATA, OF_RUNS, activate_env
export RECIPE_DIR=$(cd ../rosette2237-cameo-inference && pwd)
export POC_ROOT=${POC_ROOT:-$OF_ROOT/plm-poc}       # everything large lives here, outside git
export POC_PYLIB=$POC_ROOT/pylib                     # fair-esm + matplotlib (hash-pinned wheels, pip --target)
export POC_WEIGHTS=$POC_ROOT/weights                 # ESM checkpoints + OpenFold SoloSeq params
export POC_DATA=$POC_ROOT/data                       # fasta/, msa_depth/, emb/, emb_raw/, adapter/
export POC_RUNS=$POC_ROOT/runs                       # one OpenFold output directory per arm
export SOLOSEQ_TRAIN_CUTOFF=2021-08-18               # latest PDB release in SoloSeq's training embeddings
export PYTHONPATH=$POC_PYLIB${PYTHONPATH:+:$PYTHONPATH}
export MPLCONFIGDIR=$POC_ROOT/cache/matplotlib
export PYTHONDONTWRITEBYTECODE=1                     # keep both recipe directories free of __pycache__
