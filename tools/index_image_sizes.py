#!/usr/bin/env python3
"""Record the pixel size of every image an annotation file references.

    python tools/index_image_sizes.py \
        --annotations data/annotations/geollava8k.json \
        --image-root /path/to/data_root \
        --output data/annotations/geollava8k.sizes.json

The result ({"<image path>": [width, height]}) is referenced from a dataset
config entry as ``"size_index"``. It only feeds the per-sample cost estimate
used to order samples (similar sequence lengths on all DDP ranks at each
step), so a missing or partial index never changes what is trained.

Only image headers are read (threaded), so even 8k x 8k scenes take
milliseconds. Needs Pillow.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None

    with open(args.annotations, "r", encoding="utf-8") as f:
        anns = [json.loads(line) for line in f if line.strip()] if args.annotations.endswith(".jsonl") else json.load(f)
    paths = set()
    for ann in anns:
        imgs = ann.get("image") or []
        paths.update([imgs] if isinstance(imgs, str) else imgs)
    paths = sorted(paths)

    def size_of(rel: str):
        try:
            with Image.open(os.path.join(args.image_root, rel)) as im:
                return rel, list(im.size)
        except Exception:
            return rel, None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sizes = dict(pool.map(size_of, paths))
    missing = [p for p, s in sizes.items() if s is None]
    sizes = {p: s for p, s in sizes.items() if s is not None}
    with open(args.output, "w") as f:
        json.dump(sizes, f)
    print(f"indexed {len(sizes):,} / {len(paths):,} images -> {args.output}", file=sys.stderr)
    if missing:
        print(f"WARNING: {len(missing):,} images unreadable or missing, e.g. {missing[0]}", file=sys.stderr)


if __name__ == "__main__":
    main()
