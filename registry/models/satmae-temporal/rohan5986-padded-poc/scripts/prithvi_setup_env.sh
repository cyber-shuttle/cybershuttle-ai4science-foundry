#!/bin/bash
# Separate env from SatMAE (torch 1.12). Prithvi-EO-2.0 needs a current stack.
set -euo pipefail
RECIPE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$RECIPE_DIR"
# shellcheck source=ice_env.sh
source "$RECIPE_DIR/scripts/ice_env.sh"
ice_source_conda

if [[ ! -x "$PRITHVI_ENV/bin/python" ]]; then
  conda create -y -p "$PRITHVI_ENV" python=3.11 pip
fi
set +u
conda activate "$PRITHVI_ENV"
set -u
pip install --upgrade pip
pip install "torch>=2.2" torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "terratorch>=1.1" pillow numpy

python - <<'PY'
import torch
from terratorch.registry import BACKBONE_REGISTRY
names = [n for n in dir(BACKBONE_REGISTRY) if "prithvi" in n.lower()]
print("python_ok torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("prithvi names on registry object", names)
PY
echo "prithvi env: $PRITHVI_ENV"
