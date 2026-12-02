"""GSD-annotated VQA dataset for Stage-2 (CS-HLoRA + SSE-U) training.

Annotation files are LLaVA-style JSON / JSONL, one conversation per record:

    {"image": "RSVQAxBEN/Images/1016.tif",          # str or list[str]
     "conversations": [{"from": "human", "value": "<image>\\n..."},
                       {"from": "gpt",   "value": "..."}],
     "source": "rsvqa_xben",
     "gsd": 10.0}                                    # see scaleearth.data.gsd

A dataset config (JSON list) points at the annotation files:

    [{"annotation_path": "...", "data_path": "<image root>", "source": "...",
      "default_gsd": -1, "sampling_rate": 1.0,
      "image_size": [120, 120],              # optional: every image has this size
      "size_index": "sizes.json"}]           # optional: {"<image path>": [w, h]}

``image_size`` / ``size_index`` only feed a per-sample cost estimate (visual
tokens), which the sampler uses to give all DDP ranks similarly sized samples
at each step. See tools/index_image_sizes.py.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .gsd import is_exact, parse_gsd

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"

# Ultra-high-resolution RS scenes (8k x 8k and beyond) exceed PIL's default
# decompression-bomb limit.
Image.MAX_IMAGE_PIXELS = 400_000_000


# Assumed token count of an image whose size is not known ahead of time. Only
# used to order samples (see BalancedScaleSampler), never for the model.
UNKNOWN_IMAGE_TOKENS = 4096.0
PIXELS_PER_TOKEN = 32 * 32  # 16 px patches, 2 x 2 merge


def load_rgb(path: str, max_pixels: Optional[int] = None) -> Image.Image:
    """Open an image as 8-bit RGB. 16-bit / float rasters (e.g. raw Sentinel-2
    GeoTIFFs) are stretched to 8 bits with a 2-98 percentile clip.

    With ``max_pixels``, a JPEG far larger than the budget is decoded at a
    reduced DCT scale (never below the budget), which makes loading an
    8k x 8k scene several times faster than a full-resolution decode."""
    img = Image.open(path)
    if max_pixels and img.format == "JPEG":
        w, h = img.size
        if w * h > max_pixels:
            r = (max_pixels / (w * h)) ** 0.5
            img.draft("RGB", (int(w * r) + 1, int(h * r) + 1))  # picks a scale >= requested
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, (2, 98))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255.0
        img = Image.fromarray(arr.astype(np.uint8))
    return img.convert("RGB")


def fit_pixels(img: Image.Image, max_pixels: int) -> Image.Image:
    """Downscale (keeping the aspect ratio) so that the area is at most ``max_pixels``."""
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = (max_pixels / (w * h)) ** 0.5
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)


def build_messages(ann: Dict[str, Any]) -> List[Dict[str, Any]]:
    """LLaVA conversation -> chat messages with one image slot per <image>."""
    images = ann.get("image") or []
    if isinstance(images, str):
        images = [images]
    n_slots = 0
    messages = []
    for turn in ann["conversations"]:
        role = "user" if turn["from"] in ("human", "user") else "assistant"
        text = turn["value"]
        if role == "assistant":
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})
            continue
        content = []
        for seg in re.split(f"({IMAGE_PLACEHOLDER})", text):
            if seg == IMAGE_PLACEHOLDER:
                content.append({"type": "image"})
                n_slots += 1
            elif seg.strip():
                content.append({"type": "text", "text": seg.strip()})
        messages.append({"role": role, "content": content})
    if n_slots != len(images):
        raise ValueError(f"{n_slots} <image> placeholders but {len(images)} images")
    return messages


def supervise_assistant_turns(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Labels that supervise only the assistant answers (content, the closing
    <|im_end|> and the newline after it); everything else is ignored."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant = tokenizer.convert_tokens_to_ids("assistant")
    ids = input_ids.tolist()
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    n = len(ids)
    pos = 0
    while pos < n - 1:
        if ids[pos] == im_start and ids[pos + 1] == assistant:
            start = pos + 3  # skip <|im_start|>, "assistant", "\n"
            end = start
            while end < n and ids[end] != im_end:
                end += 1
            if end < n:
                labels[start : end + 2] = input_ids[start : end + 2]
            pos = end
        pos += 1
    return labels


def set_pixel_budget(processor, min_pixels: int, max_pixels: int) -> None:
    """Qwen3-VL resizes each image so that its area lies in [min, max] pixels."""
    ip = processor.image_processor
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = min_pixels
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = max_pixels
    if isinstance(getattr(ip, "size", None), dict):
        ip.size["shortest_edge"] = min_pixels
        ip.size["longest_edge"] = max_pixels


def read_annotations(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


class GSDVQADataset(Dataset):
    """Lazy image-text dataset that also exposes per-sample GSD metadata.

    ``gsd_lo`` / ``gsd_hi`` (numpy arrays, metres) are available without
    touching any image, which is what the BalancedScaleSampler consumes.
    """

    def __init__(
        self,
        processor,
        dataset_configs: Sequence[Dict[str, Any]],
        min_pixels: int = 3136,
        max_pixels: int = 12_845_056,
        model_max_length: int = 16_384,
        max_samples: Optional[int] = None,
        seed: int = 0,
    ):
        super().__init__()
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model_max_length = model_max_length
        self.max_pixels = max_pixels
        set_pixel_budget(processor, min_pixels, max_pixels)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

        rng = random.Random(seed)
        # Records are kept as JSON strings: far fewer Python objects, so forked
        # dataloader workers do not page-fault the whole annotation set.
        self._records: List[str] = []
        self.source_names: List[str] = []
        source_ids: List[int] = []
        lo_list: List[float] = []
        hi_list: List[float] = []
        cost_list: List[float] = []
        self.min_pixels = min_pixels

        for cfg in dataset_configs:
            anns = read_annotations(cfg["annotation_path"])
            rate = float(cfg.get("sampling_rate", 1.0))
            if rate < 1.0:
                anns = rng.sample(anns, int(len(anns) * rate))
            default_source = cfg.get("source", "unknown")
            default_gsd = cfg.get("default_gsd", -1)
            data_path = cfg.get("data_path", "")
            fixed_size = cfg.get("image_size")
            size_index = {}
            if cfg.get("size_index"):
                if os.path.exists(cfg["size_index"]):
                    with open(cfg["size_index"]) as f:
                        size_index = json.load(f)
                else:
                    logger.warning("size_index %s not found: image costs unknown", cfg["size_index"])
            n_exact = 0
            for ann in anns:
                source = ann.get("source", default_source)
                if source not in self.source_names:
                    self.source_names.append(source)
                lo, hi = parse_gsd(ann.get("gsd", default_gsd))
                n_exact += is_exact(lo, hi)
                images = ann.get("image") or []
                if isinstance(images, str):
                    images = [images]
                self._records.append(
                    json.dumps(
                        {
                            "image": [os.path.join(data_path, p) for p in images],
                            "conversations": ann["conversations"],
                        },
                        ensure_ascii=False,
                    )
                )
                source_ids.append(self.source_names.index(source))
                lo_list.append(lo)
                hi_list.append(hi)
                sizes = [tuple(fixed_size) if fixed_size else size_index.get(p) for p in images]
                text_chars = sum(len(t["value"]) for t in ann["conversations"])
                cost_list.append(self._estimate_tokens(sizes, max_pixels) + text_chars / 4.0)
            logger.info(
                "loaded %d samples (%d exact-GSD) from %s", len(anns), n_exact, cfg["annotation_path"]
            )

        self.gsd_lo = np.asarray(lo_list, dtype=np.float32)
        self.gsd_hi = np.asarray(hi_list, dtype=np.float32)
        self.source_ids = np.asarray(source_ids, dtype=np.int64)
        # estimated sequence length (tokens) per sample, for cost-aware ordering
        self.costs = np.asarray(cost_list, dtype=np.float32)

        if max_samples is not None and 0 < max_samples < len(self._records):
            keep = sorted(rng.sample(range(len(self._records)), max_samples))
            self._records = [self._records[i] for i in keep]
            self.gsd_lo, self.gsd_hi = self.gsd_lo[keep], self.gsd_hi[keep]
            self.source_ids = self.source_ids[keep]
            self.costs = self.costs[keep]

        self._warned = 0

    def __len__(self) -> int:
        return len(self._records)

    def _estimate_tokens(self, sizes, max_pixels: int) -> float:
        """Visual tokens after the processor's resize, from (w, h) sizes."""
        if not sizes:
            return 0.0
        budget = max_pixels // len(sizes)  # multi-image samples share the budget
        total = 0.0
        for size in sizes:
            if size is None:
                total += min(UNKNOWN_IMAGE_TOKENS, budget / PIXELS_PER_TOKEN)
            else:
                total += min(max(size[0] * size[1], self.min_pixels), budget) / PIXELS_PER_TOKEN
        return total

    def summary(self) -> str:
        exact = int(((self.gsd_lo > 0) & (self.gsd_hi == self.gsd_lo)).sum())
        ranged = int(((self.gsd_lo > 0) & (self.gsd_hi > self.gsd_lo)).sum())
        per_source = {
            name: int((self.source_ids == i).sum()) for i, name in enumerate(self.source_names)
        }
        return (
            f"{len(self)} samples | exact={exact} range={ranged} "
            f"unknown={len(self) - exact - ranged} | {per_source}"
        )

    def __getitem__(self, i: int) -> Dict[str, Any]:
        try:
            return self._get(i)
        except Exception as e:  # missing / corrupt image, over-long sample, ...
            self._warn(i, e)
        # Fall back to other samples (deterministic in i) instead of crashing a
        # multi-day run because of one bad file.
        rng = random.Random(i)
        for _ in range(20):
            j = rng.randrange(len(self))
            try:
                return self._get(j)
            except Exception as e:
                self._warn(j, e)
        raise RuntimeError(f"sample {i} and 20 fallbacks all failed; check the image root")

    def _warn(self, i: int, e: Exception) -> None:
        self._warned += 1
        if self._warned <= 20 or self._warned % 1000 == 0:
            logger.warning("skipping sample %d (%s: %s) [%d skipped so far]", i, type(e).__name__, e, self._warned)

    def _get(self, i: int) -> Dict[str, Any]:
        ann = json.loads(self._records[i])
        messages = build_messages(ann)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        # multi-image samples share one pixel budget, so that e.g. a bi-temporal
        # pair still fits into model_max_length
        budget = self.max_pixels // max(1, len(ann["image"]))
        images = [load_rgb(p, budget) for p in ann["image"]]
        if len(images) > 1:
            images = [fit_pixels(im, budget) for im in images]
        enc = self.processor(text=[text], images=images or None, return_tensors="pt")

        input_ids = enc["input_ids"][0]
        labels = supervise_assistant_turns(input_ids, self.tokenizer)
        if input_ids.shape[0] > self.model_max_length:
            image_pos = (input_ids == self.image_token_id).nonzero()
            if image_pos.numel() and int(image_pos.max()) >= self.model_max_length:
                raise ValueError(
                    f"{input_ids.shape[0]} tokens: image tokens exceed model_max_length={self.model_max_length}"
                )
            input_ids = input_ids[: self.model_max_length]
            labels = labels[: self.model_max_length]

        item = {
            "input_ids": input_ids,
            "labels": labels,
            "gsd_lo": float(self.gsd_lo[i]),
            "gsd_hi": float(self.gsd_hi[i]),
            # Item keys must be argument names of ScaleEarthModel.forward: the HF
            # Trainer drops every other key before collation.
            "source_ids": int(self.source_ids[i]),
            "image_counts": len(images),
        }
        if images:
            item["pixel_values"] = enc["pixel_values"]
            item["image_grid_thw"] = enc["image_grid_thw"]
        return item
