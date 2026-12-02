# ScaleEarth

Code for **"One Adapter, Every Resolution: Gated Low-Rank Adaptation for Remote Sensing VLMs"**
([arXiv:2605.07562](https://arxiv.org/abs/2605.07562)).

Remote sensing imagery spans ground sampling distances (GSD) from centimetres to tens of metres.
ScaleEarth conditions a single LoRA on the continuous scalar `s = log10(GSD)` instead of ignoring
GSD or pasting it into the prompt:

- **CS-HLoRA** gates the rank dimensions of one shared LoRA with sigmoid functions of `s`.
  The thresholds are initialised at object / structure / semantic scales and stay trainable.
- **SSE-U** is a heteroscedastic head on frozen ViT features that estimates `s` with a calibrated
  uncertainty, so the model also works when the image has no GSD metadata.

```
ΔW(s) = (α_lora / r) · B · diag(h(s)) · A        h_k(s) = σ(α · (τ_k − s))        s = log10(GSD)

rank 0–10   object      τ = 0   active for GSD ≲ 1 m
rank 11–31  structure   τ = 1   active for GSD ≲ 10 m
rank 32–63  semantic    τ = 4   always active
```

This repository contains the Stage-2 training code (CS-HLoRA + SSE-U on a frozen Qwen3-VL
backbone, bf16), scale-conditioned inference, and the data converters for RSVQA-xBEN and
GeoLLaVA-8K.

## How it works

Training optimises `L = L_VLM(s_eff) + λ_gsd · L_nll` with the backbone frozen. Everything happens
in one forward pass:

1. The frozen ViT encodes the image once. Hooks mean-pool the pre-merger patch tokens of its
   third-last and second-last blocks.
2. SSE-U maps the pooled feature to `(μ, log σ²)`, a Gaussian over `s`. It is trained with the
   Gaussian NLL on samples whose GSD is known exactly.
3. The effective scale `s_eff` of each sample is resolved and written to the gates:

   | GSD annotation | training | inference |
   |---|---|---|
   | exact (`0.15`) | `log10(g)`; replaced by `μ` with probability `p_e2e = 0.2` | `log10(g)` |
   | range (`[0.3, 0.8]`) | uniform draw in `[log10 lo, log10 hi]` | log-midpoint |
   | unknown (`-1`) | `μ` | `μ` if `σ < 0.3`, else the 1 m fallback |

4. The LLM blocks run with CS-HLoRA on all attention (`q/k/v/o`) and FFN (`gate/up/down`)
   projections. The ViT and the projector are not adapted.

`λ_gsd` is 0.3 for the first 10% of steps and 0.1 afterwards. Each optimizer step is fed by a
`BalancedScaleSampler` window with at least 25% exact-GSD samples and at least two GSD tiers.

## Installation

```bash
git clone https://github.com/ForeverBlue816/ScaleEarth.git && cd ScaleEarth
conda create -n scaleearth python=3.11 && conda activate scaleearth
pip install torch torchvision            # pick the wheel that matches your CUDA
pip install -r requirements.txt && pip install -e . --no-deps
```

Requires `transformers >= 4.57` (Qwen3-VL support). `flash-attn` is optional; without it the
model uses PyTorch SDPA attention.

## Data

Every sample is one LLaVA-style conversation with a `gsd` field in metres per pixel:

```json
{"image": "RSVQAxBEN/Images/1016.tif",
 "conversations": [{"from": "human", "value": "<image>\nAre some water bodies present in the image?\nAnswer the question using a single word or phrase."},
                   {"from": "gpt", "value": "yes"}],
 "source": "rsvqa_xben",
 "gsd": 10.0}
```

`gsd` is a positive number (exact), a `[lo, hi]` pair (range) or `-1` (unknown).

| Corpus | Samples | GSD | Converter |
|---|---|---|---|
| RSVQA-xBEN (train split) | 354,000 QA over 344,385 images | exact, 10 m (Sentinel-2) | `tools/convert_rsvqa_xben.py` |
| GeoLLaVA-8K | 80,117 (16,933 exact, 63,184 range) | 0.3–0.5 m exact, or a per-source range | `tools/prepare_geollava8k.py` |

```bash
# RSVQA-xBEN: questions/answers from https://zenodo.org/records/5084904
python tools/convert_rsvqa_xben.py \
    --questions RSVQAxBEN_split_train_questions.json \
    --answers   RSVQAxBEN_split_train_answers.json \
    --output    data/annotations/rsvqa_xben_train.json

# GeoLLaVA-8K: ft3_whole_shuffle.json from the HF dataset initiacms/GeoLLaVA-Data
python tools/prepare_geollava8k.py \
    --input  ft3_whole_shuffle.json \
    --output data/annotations/geollava8k.json

# validate annotations, and the images once they are on disk
python tools/check_data.py configs/datasets_xben_geollava8k.json --check-images --open 100
```

The xBEN converter streams the multi-GB release files in under 1 GB of RAM and draws a
deterministic, per-image-balanced subsample: every image contributes one question before any
image contributes a second. The GeoLLaVA-8K script recovers the source dataset of each sample
from its image path, attaches that source's GSD, and adds the missing `<image>` placeholder of
the two-image change samples.

Expected image layout under the `data_path` of the dataset config:

```
<data_root>/RSVQAxBEN/Images/<img_id>.tif        # Images.zip of the Zenodo record
<data_root>/GeoLLaVA-8K/ft3_synthetic/...        # image archive of initiacms/GeoLLaVA-Data
<data_root>/GeoLLaVA-8K/DOTA/...  HRSCD/...  MiniFrance/...
```

## Training

Set `base_model`, `dataset_config` and `output_dir` in
[`configs/stage2_xben_geollava8k.yaml`](configs/stage2_xben_geollava8k.yaml), or pass them on
the command line (the command line overrides the YAML):

```bash
# one GPU
python -m scaleearth.train --config configs/stage2_xben_geollava8k.yaml \
    --base_model /path/to/stage1 --output_dir runs/stage2

# several GPUs on one node (DDP)
torchrun --nproc_per_node 4 -m scaleearth.train --config configs/stage2_xben_geollava8k.yaml \
    --base_model /path/to/stage1 --output_dir runs/stage2
```

`base_model` is the RS-adapted Stage-1 backbone (a Qwen3-VL-8B checkpoint, local directory or
Hub id). The recipe follows the paper: rank 64, `α_lora` 32, AdamW at 1e-4 for both the adapters
and SSE-U, cosine schedule with 5% warm-up, weight decay 1e-3, gradient clipping 5.0, one epoch,
images of 3,136 to 12,845,056 pixels, 16,384 tokens. The effective batch is
`per_device_train_batch_size × gradient_accumulation_steps × num_gpus` and is 256 in the paper
(1 × 16 × 16 GPUs); the config ships `1 × 64` for 4 GPUs.

Things worth knowing:

- **Checkpoints are small.** Only the adapters and SSE-U are written
  (`cshlora_adapters.safetensors`, `sse_u.safetensors`, `scaleearth_config.json`); the backbone is
  never re-saved. Re-running the same command resumes from the newest `checkpoint-*`.
- **Trainable parameters stay in float32** while the frozen backbone is bf16. At bf16 precision
  an update of 1e-4 on `τ = 1` or `τ = 4` rounds to zero, which would freeze the thresholds.
- **The LM head is applied only at supervised positions**, which gives the same loss as the
  standard causal-LM loss without building a `[16k, 152k]` logit matrix.
- **Weight decay does not pull `τ` or `α` towards zero.** `τ` is decayed towards its
  initialisation instead (`tau_anchor_decay`), `α` is not decayed.
- Logged per step: `vlm_loss`, `gsd_nll`, the SSE-U error and σ, the share of SSE-routed
  samples, the mean `τ` of each rank group and the mean `α`.

### Slurm

[`scripts/slurm/`](scripts/slurm) holds a single-node workflow. Edit `env.sh`, then from the
repository root:

```bash
bash   scripts/slurm/setup_env.sh           # conda env on fast project storage
sbatch scripts/slurm/download_assets.sh     # checkpoint, images, annotations, dataset config
sbatch scripts/slurm/smoke_test.sbatch      # 1 GPU: a few steps, resume, one inference
sbatch scripts/slurm/train_stage2.sbatch    # 4 GPUs, DDP, auto-resume, requeue-safe
```

The scripts request GPUs by model (`--gpus=pro6000:4`) and leave CPU and memory to the
scheduler; adjust the `#SBATCH` lines to your site. Run the smoke test before the multi-GPU job.

## Inference

```bash
# no metadata: SSE-U estimates the scale, 1 m fallback when it is unsure
python -m scaleearth.infer --base_model /path/to/stage1 --adapter runs/stage2/adapter_final \
    --image scene.png --question "How many buildings are visible?"

# with sensor metadata
python -m scaleearth.infer ... --gsd 0.3

# GSD spoofing: answer the same question at g* × 10^δ
python -m scaleearth.infer ... --sweep=-1,-0.5,0,0.5,1
```

```python
from scaleearth.infer import load, answer

model, processor = load("/path/to/stage1", "runs/stage2/adapter_final")
out = answer(model, processor, ["scene.png"], "What can you see on both sides of the river?")
# {'answer': ..., 'gsd_used': 0.42, 'gsd_source': 'sse', 'sse_gsd': 0.42, 'sse_sigma': 0.11}
```

## Repository layout

```
scaleearth/
  models/cs_hlora.py     gated LoRA layer, injection into the LLM blocks
  models/sse_u.py        heteroscedastic scale head + Gaussian NLL
  models/scaleearth.py   backbone wrapper: ViT hooks, scale resolver, loss, generate, save/load
  data/                  GSD schema, dataset, collator, BalancedScaleSampler
  train.py               Stage-2 trainer (HF Trainer, single GPU or DDP)
  infer.py               scale-conditioned decoding and the GSD sweep
tools/                   dataset converters and the data checker
configs/                 training recipe and dataset config
scripts/slurm/           cluster workflow
tests/                   unit and end-to-end tests on a tiny random Qwen3-VL (CPU)
```

```bash
pip install pytest && pytest tests -q
```

## Status

Released here: Stage-2 training and inference in bf16. Not included yet: the Stage-1
full-parameter SFT script (it is a standard Qwen3-VL fine-tune on RS-GPT4V; see App. C.1 of the
paper for the recipe), the 4-bit QLoRA variant, the GeoScale-VQA generation pipeline, and the
analysis scripts behind the paper's figures.

## Citation

```bibtex
@article{zhang2026scaleearth,
  title   = {One Adapter, Every Resolution: Gated Low-Rank Adaptation for Remote Sensing VLMs},
  author  = {Zhang, Song and Chen, Yanlong and Chen, Yining and Zhang, Xiaowei and Li, Yawei},
  journal = {arXiv preprint arXiv:2605.07562},
  year    = {2026}
}
```

## Acknowledgements and licences

The code is released under the MIT licence. It builds on
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and 🤗 Transformers. The datasets keep their own
terms: [RSVQAxBEN](https://zenodo.org/records/5084904) is CC BY 4.0, and GeoLLaVA-8K and its
source imagery are for non-commercial research use. Please cite the original datasets when you
use them.
