#!/usr/bin/env python3
"""Validate a Stage-2 dataset config before spending GPU hours on it.

Checks every annotation record (conversation structure, <image> placeholders
vs. images, GSD field), prints the GSD composition per source and tier, and
optionally verifies that the images exist and decode.

    python tools/check_data.py configs/datasets_xben_geollava8k.json
    python tools/check_data.py configs/datasets_xben_geollava8k.json --check-images --open 200

Exit code 1 if any record is malformed or any checked image is missing.
Standard library only (Pillow is needed just for --open).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

# Load the GSD schema straight from its file: importing the `scaleearth`
# package would pull in torch, which this checker does not need.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_se_gsd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scaleearth", "data", "gsd.py")
)
_gsd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gsd)
TIER_NAMES, is_exact, is_range = _gsd.TIER_NAMES, _gsd.is_exact, _gsd.is_range
parse_gsd, scale_bin = _gsd.parse_gsd, _gsd.scale_bin


def load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def check_record(ann: dict) -> str:
    conv = ann.get("conversations")
    if not isinstance(conv, list) or len(conv) < 2:
        return "needs at least one human and one gpt turn"
    if conv[0].get("from") not in ("human", "user"):
        return "first turn is not from the human"
    if not any(t.get("from") in ("gpt", "assistant") and str(t.get("value", "")).strip() for t in conv):
        return "no non-empty assistant answer"
    images = ann.get("image") or []
    if isinstance(images, str):
        images = [images]
    slots = sum(str(t.get("value", "")).count("<image>") for t in conv if t.get("from") in ("human", "user"))
    if slots != len(images):
        return f"{slots} <image> placeholders vs {len(images)} images"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_config")
    ap.add_argument("--check-images", action="store_true", help="os.path.exists on every referenced image")
    ap.add_argument("--open", type=int, default=0, metavar="N", help="decode N random images per dataset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.dataset_config) as f:
        configs = json.load(f)

    failed = False
    total = Counter()
    for cfg in configs:
        path, root = cfg["annotation_path"], cfg.get("data_path", "")
        print(f"\n== {cfg.get('source', '?')}: {path}\n   image root: {root or '(none)'}")
        if not os.path.exists(path):
            print("   ERROR: annotation file not found")
            failed = True
            continue
        anns = load(path)
        bad = Counter()
        kinds = Counter()
        by_source = defaultdict(Counter)
        images = set()
        for ann in anns:
            err = check_record(ann)
            if err:
                bad[err] += 1
                continue
            lo, hi = parse_gsd(ann.get("gsd", cfg.get("default_gsd", -1)))
            kind = "exact" if is_exact(lo, hi) else "range" if is_range(lo, hi) else "unknown"
            tier = scale_bin(lo, hi)
            kinds[kind] += 1
            by_source[ann.get("source", cfg.get("source", "unknown"))][
                (kind, TIER_NAMES[tier] if tier >= 0 else "-")
            ] += 1
            imgs = ann.get("image") or []
            images.update([imgs] if isinstance(imgs, str) else imgs)
        print(f"   {len(anns):,} records, {len(images):,} distinct images | "
              + ", ".join(f"{k}={v:,}" for k, v in sorted(kinds.items())))
        for src, c in sorted(by_source.items()):
            print(f"     {src:<24}" + "  ".join(f"{k}/{t}:{v:,}" for (k, t), v in sorted(c.items())))
        for err, n in bad.most_common():
            print(f"   ERROR ({n:,} records): {err}")
            failed = True
        total.update(kinds)

        images = sorted(images)
        if args.check_images:
            missing = [p for p in images if not os.path.exists(os.path.join(root, p))]
            print(f"   images on disk: {len(images) - len(missing):,} / {len(images):,}")
            if missing:
                failed = True
                for p in missing[:5]:
                    print(f"     missing: {os.path.join(root, p)}")
        if args.open:
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            sizes = Counter()
            rng = random.Random(args.seed)
            for p in rng.sample(images, min(args.open, len(images))):
                try:
                    with Image.open(os.path.join(root, p)) as im:
                        im.load()
                        sizes[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
                except Exception as e:
                    failed = True
                    print(f"     cannot decode {p}: {type(e).__name__}: {e}")
            print("   decoded sizes: " + ", ".join(f"{k} ({v})" for k, v in sizes.most_common(6)))

    n = sum(total.values())
    if n:
        print(f"\nTOTAL {n:,} usable records: " + ", ".join(f"{k}={v:,} ({100 * v / n:.1f}%)" for k, v in sorted(total.items())))
        if total["exact"] == 0:
            print("WARNING: no exact-GSD samples, so SSE-U receives no supervision")
    print("FAILED" if failed else "OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
