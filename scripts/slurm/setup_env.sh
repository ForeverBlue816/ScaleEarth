#!/bin/bash
# Create the conda environment. Run once on a login node from the repo root:
#     bash scripts/slurm/setup_env.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
se_check_project

set +u  # conda / Lmod scripts read unset variables
module load Miniforge3
if [[ ! -d "$SE_ENV" ]]; then
    conda create -y -p "$SE_ENV" -c conda-forge python=3.11 p7zip
fi
set -u
se_activate

# CUDA 12.8 wheels: required by RTX PRO 6000 Blackwell (sm_120) cards and fine
# on older GPUs. Use another index (e.g. cu124) if your driver is older.
pip install --upgrade pip
pip install torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
pip install -r requirements.txt
pip install -e . --no-deps

# Optional: flash-attention 2. Without it the model uses PyTorch SDPA
# (attn_implementation: auto). It compiles from source on most setups, so build
# it inside a GPU job rather than on the login node:
#     pip install flash-attn --no-build-isolation

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
PY
echo "Environment ready: source activate $SE_ENV"
