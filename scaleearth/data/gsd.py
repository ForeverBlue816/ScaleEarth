"""GSD annotation schema shared by the dataset, the sampler and the tools.

Every sample carries a ``gsd`` field in metres per pixel:

  * ``float > 0``  exact GSD: gates use it, and it supervises SSE-U (L_nll)
  * ``[lo, hi]``   range: a scale is drawn uniformly in log-space at training
                   time, the log-midpoint (geometric mean) is used at eval
  * ``-1`` / missing  unknown: the SSE-U estimate conditions the gates

Internally a GSD is a ``(lo, hi)`` pair: ``lo == hi > 0`` for exact,
``0 < lo < hi`` for a range and ``(-1, -1)`` for unknown.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

UNKNOWN = (-1.0, -1.0)

# GeoScale-VQA tiers (paper Sec. 2.1): high < 0.2 m <= mid < 1 m <= low-A < 10 m <= low-B
TIER_EDGES = (0.2, 1.0, 10.0)
TIER_NAMES = ("high", "mid", "low-A", "low-B")


def parse_gsd(raw: Any) -> Tuple[float, float]:
    """Normalise a raw ``gsd`` annotation into ``(lo, hi)``."""
    if isinstance(raw, bool) or raw is None:
        return UNKNOWN
    if isinstance(raw, (int, float)):
        g = float(raw)
        return (g, g) if g > 0 and math.isfinite(g) else UNKNOWN
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            lo, hi = float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            return UNKNOWN
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi <= 0:
            return UNKNOWN
        if lo > hi:
            lo, hi = hi, lo
        return (lo, hi)
    return UNKNOWN


def is_exact(lo: float, hi: float) -> bool:
    return lo > 0 and hi == lo


def is_range(lo: float, hi: float) -> bool:
    return lo > 0 and hi > lo


def representative_gsd(lo: float, hi: float) -> float:
    """Exact value, or the geometric mean of a range; -1 for unknown."""
    if lo <= 0:
        return -1.0
    return lo if hi <= lo else math.sqrt(lo * hi)


def tier_index(gsd: float) -> int:
    """Index into ``TIER_NAMES``; -1 for an unknown GSD."""
    if gsd <= 0:
        return -1
    for i, edge in enumerate(TIER_EDGES):
        if gsd < edge:
            return i
    return len(TIER_EDGES)


def scale_bin(lo: float, hi: float) -> int:
    return tier_index(representative_gsd(lo, hi))
