#!/bin/bash
#SBATCH --job-name=se-download
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Fetch everything Stage 2 needs: the Stage-1 checkpoint, the images of the
# six GeoScale-VQA sources, the annotation JSONs, and a dataset config with
# absolute paths. CPU only; every step is idempotent. From the repo root:
#
#     sbatch scripts/slurm/download_assets.sh              # all steps
#     bash   scripts/slurm/download_assets.sh model xben   # or selected steps
#
# Steps: model rsvqa_lr rsvqa_hr xben patternnet geollava mtsccd annotations index config check
#
# Needs ~230 GB under $SE_PROJECT (about 100 GB of it archives in
# $SE_DATA_ROOT/_downloads, which can be deleted once `check` prints OK).
#
# Two things cannot be scripted:
#   * the checkpoint repo may be private  -> `hf auth login` once, or export HF_TOKEN
#   * MtSCCD images are only on the authors' SharePoint (see step `mtsccd`), and
#     the MtSCCD-VQA / PatternNet-VQA annotation files are not public: copy them
#     into data/annotations/ (see step `annotations`).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/env.sh
se_check_project
se_activate

STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(model rsvqa_lr rsvqa_hr xben patternnet geollava mtsccd annotations index config check)
DL=$SE_DATA_ROOT/_downloads
EX=$SE_DATA_ROOT/_extracted
ANN=data/annotations
Z_LR=https://zenodo.org/api/records/6344334/files
Z_HR=https://zenodo.org/api/records/6344367/files
Z_XBEN=https://zenodo.org/api/records/5084904/files
mkdir -p "$DL" "$EX" "$ANN"

fetch() {  # fetch <url> <dest>   (resumable, skipped when complete)
    [[ -f "$2.done" ]] && return 0
    wget -c -nv -O "$2" "$1" && touch "$2.done"
}

link_parent_of() {  # link_parent_of <search root> <find args...> -- <link path>
    local root=$1; shift
    local args=(); while [[ $1 != -- ]]; do args+=("$1"); shift; done; shift
    local hit; hit=$(find "$root" "${args[@]}" -print -quit)
    [[ -n "$hit" ]] || { echo "nothing matching ${args[*]} under $root" >&2; return 1; }
    mkdir -p "$(dirname "$1")"; ln -sfn "$(dirname "$hit")" "$1"
    echo "linked $1 -> $(dirname "$hit")"
}

for step in "${STEPS[@]}"; do
echo "===== $step ($(date '+%F %T'))"
case $step in
model)          # ~17.5 GB
    hf download "$SE_BASE_REPO" --local-dir "$SE_MODEL_DIR"
    ;;
rsvqa_lr)       # 95 MB, 772 Sentinel-2 tiles -> RSVQA_LR/Images_LR/<img_id>.tif
    fetch "$Z_LR/Images_LR.zip/content" "$DL/RSVQA_LR_Images.zip"
    7z x -y -o"$EX/rsvqa_lr" "$DL/RSVQA_LR_Images.zip" > /dev/null
    link_parent_of "$EX/rsvqa_lr" -type f -name "*.tif" -- "$SE_DATA_ROOT/RSVQA_LR/Images_LR"
    ;;
rsvqa_hr)       # 13.5 GB, 10,659 USGS tiles -> RSVQA_HR/Data/<img_id>.tif
    fetch "$Z_HR/Images.tar/content" "$DL/RSVQA_HR_Images.tar"
    mkdir -p "$EX/rsvqa_hr" && tar -xf "$DL/RSVQA_HR_Images.tar" -C "$EX/rsvqa_hr"
    link_parent_of "$EX/rsvqa_hr" -type f -name "*.tif" -- "$SE_DATA_ROOT/RSVQA_HR/Data"
    ;;
xben)           # 16 GB, BigEarthNet RGB patches -> RSVQAxBEN/Images/<img_id>.tif
    fetch "$Z_XBEN/Images.zip/content" "$DL/RSVQAxBEN_Images.zip"
    7z x -y -o"$EX/xben" "$DL/RSVQAxBEN_Images.zip" > /dev/null
    link_parent_of "$EX/xben" -type f -name "*.tif" -- "$SE_DATA_ROOT/RSVQAxBEN/Images"
    ;;
patternnet)     # 1.4 GB -> PatternNet/images/<class>/<class>NNN.jpg
    if [[ -d "$SE_DATA_ROOT/PatternNet/images/airplane" ]]; then   # already placed by the user
        echo "found $SE_DATA_ROOT/PatternNet/images ($(find -L "$SE_DATA_ROOT/PatternNet/images" -name '*.jpg' | wc -l) jpg files), not downloading"
    else
        hf download torchgeo/PatternNet PatternNet.zip --repo-type dataset --local-dir "$DL/patternnet"
        7z x -y -o"$EX/patternnet" "$DL/patternnet/PatternNet.zip" > /dev/null
        link_parent_of "$EX/patternnet" -type d -name airplane -- "$SE_DATA_ROOT/PatternNet/images"
    fi
    ;;
geollava)       # 48 x 1 GB split zip -> GeoLLaVA-8K/ft3_synthetic/..., GeoLLaVA-8K/DOTA/..., ...
    hf download initiacms/GeoLLaVA-Data --repo-type dataset \
        --include "geollava_raw_format/*" --local-dir "$DL/geollava"
    7z x -y -o"$EX/geollava" "$DL/geollava/geollava_raw_format/geollava_raw_format_images.zip" > /dev/null
    link_parent_of "$EX/geollava" -maxdepth 4 -type d -name ft3_synthetic -- "$SE_DATA_ROOT/GeoLLaVA-8K"
    ;;
mtsccd)         # manual: expected at MtSCCD/MtSCCD_LUCD/{Train,Validation,Test}/...
    if [[ -d "$SE_DATA_ROOT/MtSCCD/MtSCCD_LUCD" ]]; then
        echo "found $SE_DATA_ROOT/MtSCCD/MtSCCD_LUCD ($(find -L "$SE_DATA_ROOT/MtSCCD/MtSCCD_LUCD" -name '*.tif' | wc -l) tif files)"
    else
        cat >&2 <<MSG
MtSCCD images are missing. They are distributed only through the authors'
SharePoint (https://sites.google.com/view/zhouwx/dataset -> MtSCCD), which needs
a browser. Place the MtSCCD_LUCD folder so that this file exists:
    $SE_DATA_ROOT/MtSCCD/MtSCCD_LUCD/Train/Time1/<name>.tif
or exclude the source for this run with  export SE_SKIP_SOURCES=mtsccd
MSG
        [[ ",${SE_SKIP_SOURCES:-}," == *,mtsccd,* ]] || exit 3
    fi
    ;;
annotations)
    # Public sources are rebuilt from the official files when absent; the
    # result must match configs/annotations.sha256.
    if [[ ! -s $ANN/rsvqa_lr_train.json ]]; then
        for f in questions answers; do fetch "$Z_LR/LR_split_train_$f.json/content" "$DL/LR_split_train_$f.json"; done
        python tools/convert_rsvqa.py --dataset lr \
            --questions "$DL/LR_split_train_questions.json" --answers "$DL/LR_split_train_answers.json" \
            --output $ANN/rsvqa_lr_train.json
    fi
    if [[ ! -s $ANN/rsvqa_hr_trainval.json ]]; then
        for s in train val; do for f in questions answers; do
            fetch "$Z_HR/USGS_split_${s}_$f.json/content" "$DL/USGS_split_${s}_$f.json"
        done; done
        python tools/convert_rsvqa.py --dataset hr \
            --questions "$DL/USGS_split_train_questions.json" "$DL/USGS_split_val_questions.json" \
            --answers "$DL/USGS_split_train_answers.json" "$DL/USGS_split_val_answers.json" \
            --output $ANN/rsvqa_hr_trainval.json
    fi
    if [[ ! -s $ANN/rsvqa_xben_train.json ]]; then
        for f in questions answers; do fetch "$Z_XBEN/RSVQAxBEN_split_train_$f.json/content" "$DL/RSVQAxBEN_split_train_$f.json"; done
        python tools/convert_rsvqa.py --dataset xben \
            --questions "$DL/RSVQAxBEN_split_train_questions.json" --answers "$DL/RSVQAxBEN_split_train_answers.json" \
            --output $ANN/rsvqa_xben_train.json
    fi
    if [[ ! -s $ANN/geollava8k.json ]]; then
        python tools/prepare_geollava8k.py \
            --input "$DL/geollava/geollava_raw_format/ft3_whole_shuffle.json" --output $ANN/geollava8k.json
    fi
    for f in mtsccd_vqa.json patternnet_vqa.json; do
        if [[ ! -s $ANN/$f ]]; then
            echo "$ANN/$f is missing: it is generated data that is not public; copy it from the workstation." >&2
            [[ ",${SE_SKIP_SOURCES:-}," == *,${f%_vqa.json},* ]] || exit 4
        fi
    done
    (cd $ANN && sha256sum --ignore-missing -c ../../configs/annotations.sha256)
    ;;
index)          # image sizes of GeoLLaVA-8K, for cost-aware sample ordering
    python tools/index_image_sizes.py --annotations $ANN/geollava8k.json \
        --image-root "$SE_DATA_ROOT" --output $ANN/geollava8k.sizes.json
    ;;
config)
    python - "$SE_DATA_ROOT" "$PWD" "${SE_SKIP_SOURCES:-}" <<'PY'
import json, os, sys
root, repo, skip = sys.argv[1], sys.argv[2], {s for s in sys.argv[3].split(",") if s}
cfg = []
for d in json.load(open("configs/datasets_geoscale.json")):
    if d["source"] in skip:
        print("SKIPPING source", d["source"])
        continue
    d["data_path"] = root
    d["annotation_path"] = os.path.join(repo, d["annotation_path"])
    if "size_index" in d:
        d["size_index"] = os.path.join(repo, d["size_index"])
    cfg.append(d)
json.dump(cfg, open("configs/datasets.local.json", "w"), indent=4)
print("wrote configs/datasets.local.json with", [d["source"] for d in cfg])
PY
    ;;
check)
    python tools/check_data.py configs/datasets.local.json --check-images --open 100
    ;;
*)
    echo "unknown step: $step" >&2; exit 2 ;;
esac
done
echo "===== all requested steps finished"
