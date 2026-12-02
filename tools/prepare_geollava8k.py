#!/usr/bin/env python3
"""GeoLLaVA-8K instruction data -> GSD-annotated JSON (GSD injection, paper Sec. 2.2).

Input: ``geollava_raw_format/ft3_whole_shuffle.json`` from the Hugging Face
dataset ``initiacms/GeoLLaVA-Data`` (or a JSON previously written by this
script, which is then simply re-validated).

For every sample the script
  1. recovers the source dataset from the image path,
  2. attaches the sensor GSD of that source: an exact value for
     single-sensor sources, a ``[lo, hi]`` range for mixed-platform ones,
  3. adds the missing ``<image>`` placeholder of two-image (change) samples,
  4. prefixes image paths with ``--image-prefix`` (default ``GeoLLaVA-8K/``),
  5. optionally drops samples whose images are absent under ``--image-root``.

Example:
    python tools/prepare_geollava8k.py \\
        --input  ft3_whole_shuffle.json \\
        --output data/annotations/geollava8k.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Any, List, Optional, Union

# metres / pixel: float = exact, [lo, hi] = range across the source's sensors
SOURCE_GSD = {
    "FAIR1M2.0": [0.3, 0.8],          # Gaofen + Google Earth
    "STAR": [0.3, 1.0],               # mixed satellite platforms
    "DOTA": [0.1, 4.5],               # Google Earth, GF-2, JL-1, aerial
    "loveda": 0.3,
    "HRSCD": 0.5,                     # IGN BD ORTHO
    "MiniFrance": 0.5,                # IGN BD ORTHO
    "opensatmap": 0.3,
    "DeepGlobe_Land_Cover": 0.5,
    "Inria": 0.3,
}

PREFIX = "GeoLLaVA-8K"


def source_of(image_path: str) -> Optional[str]:
    """``ft3_synthetic/<source>/...`` or ``<source>[-year][-n]/...``."""
    parts = image_path.split("/")
    if parts[0] == PREFIX:
        parts = parts[1:]
    name = parts[1] if parts[0] == "ft3_synthetic" and len(parts) > 1 else parts[0]
    if name in SOURCE_GSD:
        return name
    # "HRSCD-2006-2", "DOTA-3", "MiniFrance-3" -> base name
    base = re.sub(r"(-\d+)+$", "", name)
    return base if base in SOURCE_GSD else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--image-prefix", default=PREFIX, help="prepended to raw image paths ('' to disable)")
    ap.add_argument("--image-root", default=None, help="drop samples whose images are missing under this root")
    ap.add_argument("--unknown-gsd", choices=("keep", "drop"), default="keep",
                    help="samples from an unrecognised source: keep with gsd=-1 (SSE-U decides) or drop")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    out: List[dict] = []
    stats: Counter = Counter()
    for item in data:
        images: Union[str, List[str]] = item.get("image") or []
        if isinstance(images, str):
            images = [images]
        if args.image_prefix:
            images = [p if p.startswith(args.image_prefix + "/") else f"{args.image_prefix}/{p}" for p in images]

        sources = {source_of(p) for p in images}
        source = sources.pop() if len(sources) == 1 else None
        gsd: Any = SOURCE_GSD.get(source, -1) if source else -1
        if gsd == -1:
            stats["unknown_source"] += 1
            if args.unknown_gsd == "drop":
                continue

        if args.image_root and not all(os.path.exists(os.path.join(args.image_root, p)) for p in images):
            stats["dropped_missing_image"] += 1
            continue

        conversations = [dict(t) for t in item["conversations"]]
        n_slots = sum(t["value"].count("<image>") for t in conversations if t["from"] in ("human", "user"))
        if n_slots < len(images):
            first = next(t for t in conversations if t["from"] in ("human", "user"))
            first["value"] = "<image>\n" * (len(images) - n_slots) + first["value"]
            stats["added_image_placeholders"] += 1
        elif n_slots > len(images):
            stats["dropped_too_many_placeholders"] += 1
            continue

        out.append({
            "id": item.get("id"),
            "image": images,
            "conversations": conversations,
            "source": source or "unknown",
            "gsd": gsd,
        })
        stats[f"source/{source or 'unknown'}"] += 1
        stats["exact" if isinstance(gsd, float) else "range" if isinstance(gsd, list) else "unknown"] += 1

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"wrote {len(out):,} / {len(data):,} samples to {args.output}", file=sys.stderr)
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
