#!/usr/bin/env python3
"""RSVQAxBEN (Zenodo 5084904) -> GSD-annotated LLaVA-style JSON.

The official release stores ~14M question / answer objects in two multi-GB
single-line JSON files. This converter streams them (a few hundred MB of RAM,
standard library only, so it is safe on a login node) and writes a
per-image-balanced subsample:

    {"id": "rsvqa_xben/25400",
     "image": "RSVQAxBEN/Images/1016.tif",
     "conversations": [{"from": "human", "value": "<image>\\nAre some water bodies ...?\\nAnswer ..."},
                       {"from": "gpt", "value": "yes"}],
     "source": "rsvqa_xben", "question_type": "presence", "gsd": 10.0}

GSD: RSVQAxBEN images are the RGB bands (B04/B03/B02) of BigEarthNet
Sentinel-2 patches, i.e. 120 x 120 px at exactly 10 m/pixel.

Sampling: questions get a deterministic pseudo-random priority (a hash of the
question id and the seed). Every image keeps its ``--per-image`` best-ranked
questions; the output takes rank-0 questions of all images first, then rank-1,
... until ``--max-samples`` is reached. The default 354,000 reproduces the
RSVQA-xBEN share of GeoScale-VQA (about one question per training image).

Example:
    python tools/convert_rsvqa_xben.py \\
        --questions RSVQAxBEN_split_train_questions.json \\
        --answers   RSVQAxBEN_split_train_answers.json \\
        --output    data/annotations/rsvqa_xben_train.json
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from collections import Counter
from typing import Any, Dict, Iterator, List, Tuple

GSD_METERS = 10.0
SUFFIX = {
    "presence": "Answer the question using a single word or phrase.",
    "LC": "Answer with the land cover class name(s), or None.",
}
DEFAULT_SUFFIX = "Answer the question using a single word or phrase."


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


def select_questions(
    questions_path: str, per_image: int, seed: int, types: set
) -> Tuple[Dict[int, List[Tuple[int, int, str, str]]], Counter]:
    """Pass 1: per image, the ``per_image`` questions with the lowest priority."""
    per_img: Dict[int, List[Tuple[int, int, str, str]]] = {}
    stats: Counter = Counter()
    for q in iter_json_array(questions_path, "questions"):
        if not q.get("active"):
            continue
        stats["active_questions"] += 1
        qtype = q.get("type", "unknown")
        stats[f"type/{qtype}"] += 1
        if types and qtype not in types:
            continue
        # max-heap on priority via negation: the root is the worst kept question
        item = (-priority(q["id"], seed), q["id"], qtype, q["question"])
        heap = per_img.setdefault(q["img_id"], [])
        if len(heap) < per_image:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    stats["images"] = len(per_img)
    return per_img, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="RSVQAxBEN_split_*_questions.json")
    ap.add_argument("--answers", required=True, help="RSVQAxBEN_split_*_answers.json")
    ap.add_argument("--output", required=True, help="output .json (list) or .jsonl")
    ap.add_argument("--image-prefix", default="RSVQAxBEN/Images",
                    help="image path prefix, relative to the dataset `data_path`")
    ap.add_argument("--image-ext", default=".tif")
    ap.add_argument("--max-samples", type=int, default=354_000, help="0 keeps per-image * n_images")
    ap.add_argument("--per-image", type=int, default=2, help="max questions kept per image")
    ap.add_argument("--types", default="", help="comma-separated question types to keep (presence, LC); default all")
    ap.add_argument("--no-suffix", action="store_true", help="do not append the answer-format instruction")
    ap.add_argument("--gsd", type=float, default=GSD_METERS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    types = {t for t in args.types.split(",") if t}
    per_img, stats = select_questions(args.questions, args.per_image, args.seed, types)
    print(f"[1/3] scanned questions in {time.time() - t0:.0f}s: "
          f"{stats['active_questions']:,} active, {stats['images']:,} images", file=sys.stderr)

    # Rank-wise fill: every image contributes its best question before any
    # image contributes a second one.
    by_rank: List[List[Tuple[int, int, int, str, str]]] = [[] for _ in range(args.per_image)]
    for img_id, heap in per_img.items():
        for rank, (neg_prio, qid, qtype, text) in enumerate(sorted(heap, reverse=True)):
            by_rank[rank].append((-neg_prio, qid, img_id, qtype, text))
    del per_img
    chosen: Dict[int, Tuple[int, str, str]] = {}
    limit = args.max_samples if args.max_samples > 0 else sum(len(r) for r in by_rank)
    for rank_items in by_rank:
        room = limit - len(chosen)
        if room <= 0:
            break
        rank_items.sort()
        for _, qid, img_id, qtype, text in rank_items[:room]:
            chosen[qid] = (img_id, qtype, text)
    del by_rank
    if len(chosen) < limit and args.max_samples > 0:
        print(f"WARNING: only {len(chosen):,} questions available with --per-image {args.per_image}; "
              f"raise it to reach {limit:,}", file=sys.stderr)

    t1 = time.time()
    answers: Dict[int, str] = {}
    for a in iter_json_array(args.answers, "answers"):
        if a.get("active") and a.get("question_id") in chosen:
            answers[a["question_id"]] = a["answer"]
    print(f"[2/3] matched {len(answers):,} answers in {time.time() - t1:.0f}s", file=sys.stderr)

    records = []
    out_stats: Counter = Counter()
    for qid in sorted(chosen):
        img_id, qtype, text = chosen[qid]
        if qid not in answers:
            out_stats["dropped_no_answer"] += 1
            continue
        prompt = f"<image>\n{text.strip()}"
        if not args.no_suffix:
            prompt += "\n" + SUFFIX.get(qtype, DEFAULT_SUFFIX)
        records.append({
            "id": f"rsvqa_xben/{qid}",
            "image": f"{args.image_prefix}/{img_id}{args.image_ext}",
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": str(answers[qid])},
            ],
            "source": "rsvqa_xben",
            "question_type": qtype,
            "gsd": args.gsd,
        })
        out_stats[f"type/{qtype}"] += 1
        if qtype == "presence":
            out_stats[f"answer/{answers[qid]}"] += 1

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
