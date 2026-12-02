"""Scale-conditioned decoding (paper Sec. 3.3) and the GSD-spoofing probe.

    # metadata-free: SSE-U estimates the scale, 1 m fallback if it is unsure
    python -m scaleearth.infer --base_model /path/to/stage1 --adapter /path/to/adapter_final \\
        --image scene.png --question "How many buildings are visible?"

    # with sensor metadata
    ... --gsd 0.3

    # GSD spoofing: answer the same question at g* x 10^delta
    ... --sweep -1,-0.5,0,0.5,1
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoProcessor

from scaleearth.data.dataset import load_rgb, set_pixel_budget
from scaleearth.models import ScaleEarthModel


def load(base_model: str, adapter: str, device_map: Optional[str] = "auto", attn_implementation: str = "auto",
         min_pixels: int = 3136, max_pixels: int = 12_845_056):
    model = ScaleEarthModel.from_pretrained(
        base_model, adapter_path=adapter, attn_implementation=attn_implementation, device_map=device_map
    ).eval()
    processor = AutoProcessor.from_pretrained(base_model)
    set_pixel_budget(processor, min_pixels, max_pixels)
    return model, processor


@torch.no_grad()
def answer(
    model: ScaleEarthModel,
    processor,
    image_paths: List[str],
    question: str,
    gsd: Optional[float] = None,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """Answer one question. ``gsd`` is the metadata GSD in metres, if known."""
    content = [{"type": "image"} for _ in image_paths] + [{"type": "text", "text": question}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    images = [load_rgb(p) for p in image_paths]
    inputs = processor(text=[text], images=images or None, return_tensors="pt").to(model.device)
    out = model.generate(
        gsd=gsd,
        image_counts=torch.tensor([len(images)]),
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    info = model.last_scale_info
    result = {
        "answer": processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
        "gsd_used": info["gsd"][0],
        "gsd_source": info["source"][0],
    }
    if "sse_gsd" in info:
        result["sse_gsd"] = info["sse_gsd"][0]
        result["sse_sigma"] = info["sse_sigma"][0]
    return result


def gsd_sweep(model, processor, image_paths, question, offsets, gsd=None, max_new_tokens=256):
    """GSD spoofing (App. A.8): feed g* x 10^delta for each log-offset delta,
    where g* is the scale the resolver would use on its own."""
    reference = answer(model, processor, image_paths, question, gsd=gsd, max_new_tokens=max_new_tokens)
    g_star = reference["gsd_used"]
    rows = []
    for delta in offsets:
        r = answer(model, processor, image_paths, question, gsd=g_star * 10.0 ** delta, max_new_tokens=max_new_tokens)
        rows.append({"delta": delta, "gsd": r["gsd_used"], "answer": r["answer"]})
    return {"reference": reference, "sweep": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_model", required=True, help="Stage-1 checkpoint (local dir or hub id)")
    ap.add_argument("--adapter", required=True, help="directory with the CS-HLoRA + SSE-U weights")
    ap.add_argument("--image", required=True, nargs="+")
    ap.add_argument("--question", required=True)
    ap.add_argument("--gsd", type=float, default=None, help="metadata GSD in m/pixel (omit if unknown)")
    ap.add_argument("--sweep", type=str, default=None, help="comma-separated log10 offsets for GSD spoofing")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_pixels", type=int, default=12_845_056)
    ap.add_argument("--attn_implementation", default="auto")
    args = ap.parse_args()

    model, processor = load(args.base_model, args.adapter, attn_implementation=args.attn_implementation,
                            max_pixels=args.max_pixels)
    if args.sweep:
        offsets = [float(x) for x in args.sweep.split(",")]
        result = gsd_sweep(model, processor, args.image, args.question, offsets, args.gsd, args.max_new_tokens)
    else:
        result = answer(model, processor, args.image, args.question, args.gsd, args.max_new_tokens)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
