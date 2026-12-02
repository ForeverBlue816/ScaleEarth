#!/bin/bash
#SBATCH --job-name=se-stage2
#SBATCH --gpus=pro6000:4
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Stage 2 (CS-HLoRA + SSE-U) on the GeoScale-VQA corpus, single node, DDP.
# Submit from the repo root:  sbatch scripts/slurm/train_stage2.sbatch
#
# * The effective batch (256, as in the paper) is kept whatever the GPU count:
#   gradient_accumulation_steps = 256 / num_gpus.
# * Re-submitting (or a requeue after preemption / the wall-time limit)
#   resumes from the newest checkpoint in the output directory.
# * Extra training arguments can be appended:  sbatch ... train_stage2.sbatch --learning_rate 5e-5
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/env.sh
se_check_project
se_activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NGPU=$(nvidia-smi -L | wc -l)
EFFECTIVE_BATCH=${EFFECTIVE_BATCH:-256}
if (( EFFECTIVE_BATCH % NGPU != 0 )); then
    echo "EFFECTIVE_BATCH=$EFFECTIVE_BATCH is not divisible by $NGPU GPUs" >&2; exit 2
fi
ACCUM=$(( EFFECTIVE_BATCH / NGPU ))
OUT=${OUT:-$SE_RUNS/stage2_geoscale}
DATASETS=${DATASETS:-configs/datasets.local.json}

echo "job ${SLURM_JOB_ID:-local} on $(hostname): ${NGPU} GPU(s), grad accumulation ${ACCUM}, output ${OUT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(--config configs/stage2_geoscale.yaml
      --base_model "$SE_MODEL_DIR" --dataset_config "$DATASETS"
      --output_dir "$OUT" --gradient_accumulation_steps "$ACCUM" "$@")

if (( NGPU > 1 )); then
    torchrun --nproc_per_node "$NGPU" -m scaleearth.train "${ARGS[@]}"
else
    python -m scaleearth.train "${ARGS[@]}"
fi
