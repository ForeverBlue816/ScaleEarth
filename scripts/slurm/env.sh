#!/bin/bash
# Site settings shared by every script in this folder. Edit the first block,
# then submit jobs from the repository root (scripts locate the repo through
# $SLURM_SUBMIT_DIR).

# ---- edit me ----------------------------------------------------------------
export SE_PROJECT=${SE_PROJECT:-/projects/CHANGE-ME}   # fast (SSD) project storage
export SE_GPU_TYPE=${SE_GPU_TYPE:-pro6000}             # GPU model requested from Slurm
export SE_BASE_REPO=${SE_BASE_REPO:-ForeverBlue/ScaleEarth}   # Stage-1 checkpoint on the HF Hub
# -----------------------------------------------------------------------------

export SE_ENV=${SE_ENV:-$SE_PROJECT/envs/scaleearth}           # conda env (kept off $HOME)
export SE_MODEL_DIR=${SE_MODEL_DIR:-$SE_PROJECT/models/ScaleEarth-stage1}
export SE_DATA_ROOT=${SE_DATA_ROOT:-$SE_PROJECT/data}          # image root: GeoLLaVA-8K/, RSVQAxBEN/
export SE_RUNS=${SE_RUNS:-$SE_PROJECT/runs}

# Keep caches and temp files out of the small $HOME and /tmp quotas.
export HF_HOME=$SE_PROJECT/.cache/huggingface
export PIP_CACHE_DIR=$SE_PROJECT/.cache/pip
export TMPDIR=$SE_PROJECT/.tmp

se_check_project() {
    if [[ "$SE_PROJECT" == *CHANGE-ME* ]]; then
        echo "Set SE_PROJECT in scripts/slurm/env.sh (or export it) first." >&2
        return 1
    fi
    mkdir -p "$SE_DATA_ROOT" "$SE_RUNS" "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$(dirname "$SE_MODEL_DIR")"
}

se_activate() {
    # conda's activation scripts read unset variables, so relax `set -u` here
    local restore_u=0
    [[ $- == *u* ]] && restore_u=1
    set +u
    module load Miniforge3 2>/dev/null || true
    # shellcheck disable=SC1091
    source activate "$SE_ENV"
    (( restore_u )) && set -u
    return 0
}
