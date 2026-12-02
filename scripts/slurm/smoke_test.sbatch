#!/bin/bash
#SBATCH --job-name=se-smoke
#SBATCH --gpus=pro6000:1
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Short end-to-end check on ONE GPU before queueing the multi-GPU job:
# environment, a few optimizer steps on the heavy (GeoLLaVA-8K) images with the
# real pixel budget, checkpoint + resume, a mixed run over every source, and
# one inference.
# Submit from the repo root:  sbatch scripts/slurm/smoke_test.sbatch
# (change the GPU type on the --gpus line if needed)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/env.sh
se_check_project
se_activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
print("cuda", torch.version.cuda, "| archs", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
PY

OUT=$SE_RUNS/smoke_${SLURM_JOB_ID:-local}
# (a) GeoLLaVA-8K only: its images hit the max_pixels budget, i.e. the memory peak.
python - <<'PY'
import json
cfg = [d for d in json.load(open("configs/datasets.local.json")) if "geollava" in d["source"]]
json.dump(cfg, open("configs/datasets.smoke.json", "w"), indent=4)
PY
HEAVY=(--config configs/stage2_geoscale.yaml
       --base_model "$SE_MODEL_DIR" --dataset_config configs/datasets.smoke.json
       --output_dir "$OUT/heavy" --max_train_samples 256 --gradient_accumulation_steps 8
       --save_steps 2 --logging_steps 1 --report_to none)
python -m scaleearth.train "${HEAVY[@]}" --max_steps 4
python -m scaleearth.train "${HEAVY[@]}" --max_steps 6          # resumes from checkpoint-4

# (b) every source, short sequences: throughput of the bulk of the corpus
python -m scaleearth.train --config configs/stage2_geoscale.yaml \
    --base_model "$SE_MODEL_DIR" --dataset_config configs/datasets.local.json \
    --output_dir "$OUT/mixed" --max_train_samples 4000 --gradient_accumulation_steps 64 \
    --max_steps 12 --save_steps 1000 --logging_steps 2 --report_to none

IMG=$(python - <<'PY'
import json
d = json.load(open("configs/datasets.smoke.json"))[0]
a = json.load(open(d["annotation_path"]))[0]
img = a["image"][0] if isinstance(a["image"], list) else a["image"]
print(d["data_path"] + "/" + img)
PY
)
python -m scaleearth.infer --base_model "$SE_MODEL_DIR" --adapter "$OUT/heavy/adapter_final" \
    --image "$IMG" --question "Describe the main land use in this image." --max_new_tokens 64
echo "SMOKE TEST PASSED"
