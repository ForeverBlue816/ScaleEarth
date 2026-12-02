#!/bin/bash
#SBATCH --job-name=se-download
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Download the Stage-1 checkpoint and the training images, build the
# annotation JSONs if they are not there yet, and write a dataset config with
# absolute paths. CPU only. Submit from the repo root:
#
#     sbatch scripts/slurm/download_assets.sh            # compute node with internet
#     bash   scripts/slurm/download_assets.sh model      # or run single steps by hand
#
# Steps (default: all): model geollava xben annotations config check
# The checkpoint repo may be private: run `hf auth login` once, or export HF_TOKEN.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/env.sh
se_check_project
se_activate

STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(model geollava xben annotations config check)
DL=$SE_DATA_ROOT/_downloads
EX=$SE_DATA_ROOT/_extracted
ANN=data/annotations
ZENODO=https://zenodo.org/api/records/5084904/files
mkdir -p "$DL" "$EX" "$ANN"

link_parent_of() {  # link_parent_of <search root> <find args...> -- <link path>
    local root=$1; shift
    local args=(); while [[ $1 != -- ]]; do args+=("$1"); shift; done; shift
    local hit; hit=$(find "$root" "${args[@]}" -print -quit)
    [[ -n "$hit" ]] || { echo "nothing matching ${args[*]} under $root" >&2; return 1; }
    mkdir -p "$(dirname "$1")"; ln -sfn "$(dirname "$hit")" "$1"
    echo "linked $1 -> $(dirname "$hit")"
}

for step in "${STEPS[@]}"; do
case $step in
model)
    hf download "$SE_BASE_REPO" --local-dir "$SE_MODEL_DIR"
    ;;
geollava)
    # 48 x 1 GB split zip (~49 GB) + the raw instruction JSON
    hf download initiacms/GeoLLaVA-Data --repo-type dataset \
        --include "geollava_raw_format/*" --local-dir "$DL/geollava"
    7z x -y -o"$EX/geollava" "$DL/geollava/geollava_raw_format/geollava_raw_format_images.zip" > /dev/null
    # annotations reference images as GeoLLaVA-8K/ft3_synthetic/..., GeoLLaVA-8K/DOTA/...
    link_parent_of "$EX/geollava" -maxdepth 4 -type d -name ft3_synthetic -- "$SE_DATA_ROOT/GeoLLaVA-8K"
    ;;
xben)
    # RSVQAxBEN RGB patches (16 GB). Annotations reference RSVQAxBEN/Images/<img_id>.tif
    wget -c -O "$DL/RSVQAxBEN_Images.zip" "$ZENODO/Images.zip/content"
    7z x -y -o"$EX/xben" "$DL/RSVQAxBEN_Images.zip" > /dev/null
    link_parent_of "$EX/xben" -type f -name "*.tif" -- "$SE_DATA_ROOT/RSVQAxBEN/Images"
    ;;
annotations)
    # Skipped when the JSONs were copied over (e.g. rsync from a workstation).
    if [[ ! -s $ANN/geollava8k.json ]]; then
        python tools/prepare_geollava8k.py \
            --input "$DL/geollava/geollava_raw_format/ft3_whole_shuffle.json" --output $ANN/geollava8k.json
    fi
    if [[ ! -s $ANN/rsvqa_xben_train.json ]]; then
        for f in questions answers; do
            wget -c -O "$DL/RSVQAxBEN_split_train_$f.json" "$ZENODO/RSVQAxBEN_split_train_$f.json/content"
        done
        python tools/convert_rsvqa_xben.py \
            --questions "$DL/RSVQAxBEN_split_train_questions.json" \
            --answers "$DL/RSVQAxBEN_split_train_answers.json" \
            --output $ANN/rsvqa_xben_train.json
    fi
    ;;
config)
    python - "$SE_DATA_ROOT" "$PWD" <<'PY'
import json, os, sys
root, repo = sys.argv[1:3]
cfg = json.load(open("configs/datasets_xben_geollava8k.json"))
for d in cfg:
    d["data_path"] = root
    d["annotation_path"] = os.path.join(repo, d["annotation_path"])
json.dump(cfg, open("configs/datasets.local.json", "w"), indent=4)
print("wrote configs/datasets.local.json")
PY
    ;;
check)
    python tools/check_data.py configs/datasets.local.json --check-images --open 100
    ;;
*)
    echo "unknown step: $step" >&2; exit 2 ;;
esac
done
