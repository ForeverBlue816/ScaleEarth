import math
import random

import pytest

from scaleearth.data.gsd import parse_gsd, representative_gsd, scale_bin, tier_index
from scaleearth.data.sampler import BalancedScaleSampler


def test_parse_gsd_three_states():
    assert parse_gsd(0.15) == (0.15, 0.15)
    assert parse_gsd(10) == (10.0, 10.0)
    assert parse_gsd([0.3, 0.8]) == (0.3, 0.8)
    assert parse_gsd([0.8, 0.3]) == (0.3, 0.8)
    for unknown in (-1, 0, None, True, "0.5", [0.3], [0, 1], float("nan")):
        assert parse_gsd(unknown) == (-1.0, -1.0)


def test_tiers_match_paper_boundaries():
    assert [tier_index(g) for g in (0.15, 0.2, 0.5, 1.0, 1.01, 10.0, 30.0)] == [0, 1, 1, 2, 2, 3, 3]
    assert tier_index(-1) == -1
    assert math.isclose(representative_gsd(0.1, 4.5), math.sqrt(0.45))
    assert scale_bin(0.3, 0.8) == 1 and scale_bin(-1, -1) == -1


def _corpus(n_exact_coarse, n_exact_fine, n_range, seed=0):
    lo = [10.0] * n_exact_coarse + [0.3] * n_exact_fine + [0.3] * n_range
    hi = [10.0] * n_exact_coarse + [0.3] * n_exact_fine + [0.8] * n_range
    idx = list(range(len(lo)))
    random.Random(seed).shuffle(idx)
    return [lo[i] for i in idx], [hi[i] for i in idx]


@pytest.mark.parametrize("window", [8, 64, 256])
def test_every_window_meets_the_constraints(window):
    lo, hi = _corpus(3540, 170, 630)  # xBEN-like: mostly exact at 10 m
    s = BalancedScaleSampler(lo, hi, window_size=window, exact_ratio=0.25, min_scale_bins=2)
    windows = s.build_windows()
    assert len(windows) == len(lo) // window
    need = math.ceil(0.25 * window)
    for w in windows:
        assert len(w) == window
        assert sum(lo[i] == hi[i] for i in w) >= need
        assert len({scale_bin(lo[i], hi[i]) for i in w}) >= 2
    flat = [i for w in windows for i in w]
    assert len(flat) == len(set(flat)) == len(s)  # one pass, no repeats


def test_range_samples_are_actually_drawn():
    lo, hi = _corpus(300, 20, 700)  # range-dominated, as in GeoLLaVA-8K
    s = BalancedScaleSampler(lo, hi, window_size=16)
    flat = list(iter(s))
    n_range = sum(hi[i] > lo[i] for i in flat)
    assert n_range > 0.6 * len(flat)
    for k in range(0, len(flat), 16):
        assert sum(lo[i] == hi[i] for i in flat[k : k + 16]) >= 4


def test_scarce_exact_samples_are_redrawn():
    lo, hi = _corpus(4, 4, 392)
    s = BalancedScaleSampler(lo, hi, window_size=16, exact_ratio=0.25)
    for w in s.build_windows():
        assert sum(lo[i] == hi[i] for i in w) >= 4


def test_deterministic_per_epoch_and_reshuffled_across_epochs():
    lo, hi = _corpus(200, 50, 150)
    a = BalancedScaleSampler(lo, hi, window_size=16, seed=7)
    b = BalancedScaleSampler(lo, hi, window_size=16, seed=7)
    assert list(a) == list(b)
    b.set_epoch(1)
    assert list(a) != list(b)


def test_single_tier_corpus_does_not_hang():
    s = BalancedScaleSampler([10.0] * 100, [10.0] * 100, window_size=8)
    assert s.min_scale_bins == 1 and len(list(s)) == 96


def test_no_exact_samples_at_all():
    s = BalancedScaleSampler([0.3] * 40, [0.8] * 40, window_size=8)
    assert s.exact_per_window == 0 and len(list(s)) == 40
