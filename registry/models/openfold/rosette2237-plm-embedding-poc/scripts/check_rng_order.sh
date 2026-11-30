#!/bin/bash
#SBATCH -J plmpoc-rngcheck
#SBATCH -p ice-gpu
#SBATCH -N 1 -n 1 -c 1
#SBATCH --gres=gpu:1
#SBATCH -C HX00
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o results/logs/%x-%j.out
# GPU job (reproducibility check): does a prediction depend on the other targets in the same OpenFold run?
# - OpenFold v2.2.0 samples MSA clusters and masks from the global torch RNG (seeded once per run) and processes
#   targets sorted by length, so each target's random draws depend on the targets before it.
# - Reruns 3 targets of the full-MSA control alone (same inputs, seed and flags) and compares them with the
#   109-target run in $POC_RUNS/msa_full_rewrite. Writes results/rng_order_check.json.
# - Usage (from registry/models/openfold/rosette2237-plm-embedding-poc): sbatch scripts/check_rng_order.sh
set -eo pipefail
source scripts/config.sh
activate_env
TAGS="7lew_B 7bcj_A 7dck_A"   # 7lew_B is processed first in both runs
CHECK=$POC_ROOT/checks/rng_order
rm -rf "$CHECK" && mkdir -p "$CHECK/fasta"
for t in $TAGS; do cp "$POC_DATA/fasta/msa109/$t.fasta" "$CHECK/fasta/"; done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python "$OF_REPO/run_pretrained_openfold.py" "$CHECK/fasta" "$OF_DATA/mmcif" \
    --use_precomputed_alignments "$POC_DATA/msa_depth/full" \
    --output_dir "$CHECK/out" \
    --config_preset model_3_ptm --openfold_checkpoint_path "$OF_PARAMS/openfold_params/finetuning_no_templ_ptm_1.pt" \
    --model_device cuda:0 --data_random_seed 42 --skip_relaxation \
    --max_template_date "$MAX_TEMPLATE_DATE" \
    --release_dates_path "$OF_DATA/mmcif_cache.json" --obsolete_pdbs_path "$OF_DATA/obsolete.dat"
TAGS="$TAGS" CHECK="$CHECK" python - <<'EOF'
import csv, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ["RECIPE_DIR"]) / "scripts"))
from evaluate import ca_metrics
from openfold.data import mmcif_parsing
from openfold.np import protein
recipe = {r["tag"]: r for r in csv.DictReader(open(Path(os.environ["RECIPE_DIR"]) / "results/data_manifest.tsv"), delimiter="\t")}
full, alone = Path(os.environ["POC_RUNS"]) / "msa_full_rewrite/predictions", Path(os.environ["CHECK"]) / "out/predictions"
out = {}
for tag in os.environ["TAGS"].split():
    t = recipe[tag]
    mm = mmcif_parsing.parse(file_id=t["pdb"], mmcif_string=(Path(os.environ["OF_DATA"]) / "mmcif" / f"{t['pdb']}.cif").read_text()).mmcif_object
    gt = mmcif_parsing.get_atom_coords(mm, t["chain"])
    a, b = (next(d.glob(f"{tag}_*_unrelaxed.pdb")).read_text() for d in (full, alone))
    la, lb = (ca_metrics(protein.from_pdb_string(x).atom_positions, *gt)["lddt_ca"] for x in (a, b))
    out[tag] = {"byte_identical": a == b, "lddt_ca_in_109_target_run": la, "lddt_ca_alone": lb, "diff": lb - la}
    print(tag, out[tag])
(Path("results") / "rng_order_check.json").write_text(json.dumps(out, indent=2) + "\n")
EOF
