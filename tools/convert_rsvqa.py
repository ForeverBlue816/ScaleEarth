#!/usr/bin/env python3
"""RSVQA releases (LR / HR / xBEN) -> GSD-annotated LLaVA-style JSON.

The three RSVQA datasets share one release format: per split, a questions
file and an answers file holding single-line JSON arrays of up to ~14M
objects. This converter streams them (well under 1 GB of RAM for xBEN,
standard library only, so it is safe on a login node) and writes

    {"id": "rsvqa_hr/1200",
     "image": "RSVQA_HR/Data/12.tif",
     "conversations": [{"from": "human", "value": "<image>\nIs a nature reserve present?\nAnswer ..."},
                       {"from": "gpt", "value": "no"}],
     "source": "rsvqa_hr", "question_type": "presence", "gsd": 0.15}

Presets (``--dataset``):

  lr    Zenodo 6344334, Sentinel-2, 256 x 256 px at 10 m. Every question.
  hr    Zenodo 6344367, USGS orthophotos, 512 x 512 px at 0.15 m. Every question.
  xben  Zenodo 5084904, BigEarthNet Sentinel-2 patches (RGB), 120 x 120 px at
        10 m. Per-image-balanced subsample of 354,000 questions.

Only pass the splits you want to train on. GeoScale-VQA uses LR train,
HR train + val and xBEN train; the test splits must stay out of training.

Subsampling (``--max-samples N``, default for xben): questions get a
deterministic pseudo-random priority (a hash of the question id and the
seed). Every image keeps its ``--per-image`` best-ranked questions; the
output takes the rank-0 question of all images first, then rank-1, ... until
N is reached, i.e. every image contributes one question before any image
contributes a second.

Examples:
    python tools/convert_rsvqa.py --dataset lr \\
        --questions LR_split_train_questions.json --answers LR_split_train_answers.json \\
        --output data/annotations/rsvqa_lr_train.json

    python tools/convert_rsvqa.py --dataset hr \\
        --questions USGS_split_train_questions.json USGS_split_val_questions.json \\
        --answers   USGS_split_train_answers.json   USGS_split_val_answers.json \\
        --output data/annotations/rsvqa_hr_trainval.json

    python tools/convert_rsvqa.py --dataset xben \\
        --questions RSVQAxBEN_split_train_questions.json --answers RSVQAxBEN_split_train_answers.json \\
        --output data/annotations/rsvqa_xben_train.json
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from collections import Counter
from typing import Any, Dict, Iterator, List, Tuple

SINGLE_WORD = "Answer the question using a single word or phrase."

# source name, GSD (m/pixel), image prefix under the data root, default sample cap (0 = all)
PRESETS = {
    "lr": dict(source="rsvqa_lr", gsd=10.0, image_prefix="RSVQA_LR/Images_LR", max_samples=0, suffix={}),
    "hr": dict(source="rsvqa_hr", gsd=0.15, image_prefix="RSVQA_HR/Data", max_samples=0, suffix={}),
    "xben": dict(
        source="rsvqa_xben", gsd=10.0, image_prefix="RSVQAxBEN/Images", max_samples=354_000,
        suffix={"LC": "Answer with the land cover class name(s), or None."},
    ),
}


def iter_json_array(path: str, key: str, chunk_size: int = 1 << 24) -> Iterator[Dict[str, Any]]:
    """Yield the objects of ``{"<key>": [ {...}, {...}, ... ]}`` without loading the file."""
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buf = f.read(chunk_size)
        while True:  # locate the opening bracket of the array
            start = buf.find(f'"{key}"')
            bracket = buf.find("[", start) if start >= 0 else -1
            if bracket >= 0:
                break
            more = f.read(chunk_size)
            if not more:
                raise ValueError(f'"{key}" array not found in {path}')
            buf += more
        i = bracket + 1
        while True:
            # skip separators, refilling the buffer when it runs out
            while True:
                n = len(buf)
                while i < n and buf[i] in " \t\r\n,":
                    i += 1
                if i < n:
                    break
                buf, i = f.read(chunk_size), 0
                if not buf:
                    return
            if buf[i] == "]":
                return
            try:
                obj, i = decoder.raw_decode(buf, i)
            except json.JSONDecodeError:
                more = f.read(chunk_size)  # object straddles the chunk boundary
                if not more:
                    raise
                buf, i = buf[i:] + more, 0
                continue
            yield obj


def priority(qid: int, seed: int) -> int:
    """splitmix64: a fixed, order-independent pseudo-random rank per question."""
    x = (qid + 0x9E3779B97F4A7C15 * (seed + 1)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def scan_questions(paths: List[str], per_image: int, seed: int, types: set, keep_all: bool):
    """Pass 1 over the question files.

    Returns ``chosen`` (qid -> (img_id, type, text)) when ``keep_all``, else
    the per-image heaps of the ``per_image`` best-ranked questions.
    """
    per_img: Dict[int, List[Tuple[int, int, str, str]]] = {}
    chosen: Dict[int, Tuple[int, str, str]] = {}
    stats: Counter = Counter()
    images = set()
    for path in paths:
        for q in iter_json_array(path, "questions"):
            if not q.get("active"):
                continue
            stats["active_questions"] += 1
            qtype = q.get("type", "unknown")
            stats[f"type/{qtype}"] += 1
            if types and qtype not in types:
                continue
            images.add(q["img_id"])
            if keep_all:
                chosen[q["id"]] = (q["img_id"], qtype, q["question"])
                continue
            # max-heap on priority via negation: the root is the worst kept question
            item = (-priority(q["id"], seed), q["id"], qtype, q["question"])
            heap = per_img.setdefault(q["img_id"], [])
            if len(heap) < per_image:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    stats["images"] = len(images)
    return chosen, per_img, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--questions", required=True, nargs="+", help="*_questions.json of the training split(s)")
    ap.add_argument("--answers", required=True, nargs="+", help="*_answers.json of the same split(s)")
    ap.add_argument("--output", required=True, help="output .json (list) or .jsonl")
    ap.add_argument("--image-prefix", default=None, help="image path prefix, relative to the dataset `data_path`")
    ap.add_argument("--image-ext", default=".tif")
    ap.add_argument("--max-samples", type=int, default=None, help="0 = every question (default: per preset)")
    ap.add_argument("--per-image", type=int, default=2, help="max questions kept per image when subsampling")
    ap.add_argument("--types", default="", help="comma-separated question types to keep; default all")
    ap.add_argument("--no-suffix", action="store_true", help="do not append the answer-format instruction")
    ap.add_argument("--gsd", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    preset = PRESETS[args.dataset]
    source = preset["source"]
    gsd = preset["gsd"] if args.gsd is None else args.gsd
    image_prefix = preset["image_prefix"] if args.image_prefix is None else args.image_prefix
    max_samples = preset["max_samples"] if args.max_samples is None else args.max_samples
    keep_all = max_samples <= 0

    t0 = time.time()
    types = {t for t in args.types.split(",") if t}
    chosen, per_img, stats = scan_questions(args.questions, args.per_image, args.seed, types, keep_all)
    print(f"[1/3] scanned questions in {time.time() - t0:.0f}s: "
          f"{stats['active_questions']:,} active, {stats['images']:,} images", file=sys.stderr)

    if not keep_all:
        # Rank-wise fill: every image contributes its best question before any
        # image contributes a second one.
        by_rank: List[List[Tuple[int, int, int, str, str]]] = [[] for _ in range(args.per_image)]
        for img_id, heap in per_img.items():
            for rank, (neg_prio, qid, qtype, text) in enumerate(sorted(heap, reverse=True)):
                by_rank[rank].append((-neg_prio, qid, img_id, qtype, text))
        del per_img
        for rank_items in by_rank:
            room = max_samples - len(chosen)
            if room <= 0:
                break
            rank_items.sort()
            for _, qid, img_id, qtype, text in rank_items[:room]:
                chosen[qid] = (img_id, qtype, text)
        del by_rank
        if len(chosen) < max_samples:
            print(f"WARNING: only {len(chosen):,} questions available with --per-image {args.per_image}; "
                  f"raise it to reach {max_samples:,}", file=sys.stderr)

    t1 = time.time()
    answers: Dict[int, str] = {}
    for path in args.answers:
        for a in iter_json_array(path, "answers"):
            if a.get("active") and a.get("question_id") in chosen:
                answers[a["question_id"]] = a["answer"]
    print(f"[2/3] matched {len(answers):,} answers in {time.time() - t1:.0f}s", file=sys.stderr)

    records = []
    out_stats: Counter = Counter()
    for qid in sorted(chosen):
        img_id, qtype, text = chosen[qid]
        if qid not in answers or not str(answers[qid]).strip():
            out_stats["dropped_no_answer"] += 1
            continue
        prompt = f"<image>\n{text.strip()}"
        if not args.no_suffix:
            prompt += "\n" + preset["suffix"].get(qtype, SINGLE_WORD)
        records.append({
            "id": f"{source}/{qid}",
            "image": f"{image_prefix}/{img_id}{args.image_ext}",
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": str(answers[qid])},
            ],
            "source": source,
            "question_type": qtype,
            "gsd": gsd,
        })
        out_stats[f"type/{qtype}"] += 1

    with open(args.output, "w", encoding="utf-8") as f:
        if args.output.endswith(".jsonl"):
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            json.dump(records, f, ensure_ascii=False)
    n_images = len({r["image"] for r in records})
    print(f"[3/3] wrote {len(records):,} QA pairs over {n_images:,} images to {args.output} "
          f"({time.time() - t0:.0f}s total)", file=sys.stderr)
    for k, v in sorted(out_stats.items()):
        print(f"      {k}: {v:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
