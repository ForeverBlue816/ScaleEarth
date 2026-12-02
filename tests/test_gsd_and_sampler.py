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


def _check(lo, hi, sampler, need):
    windows = sampler.build_windows()
    w = sampler.window_size
    assert len(windows) == sampler.num_windows and len(sampler) == len(windows) * w
    for win in windows:
        assert len(win) == w
        assert sum(lo[i] == hi[i] for i in win) >= need
    flat = [i for win in windows for i in win]
    assert set(flat) == set(range(len(lo)))  # every sample is drawn
    return windows, flat


@pytest.mark.parametrize("window", [8, 64, 256])
def test_every_window_meets_the_constraints_and_every_sample_is_drawn(window):
    lo, hi = _corpus(3540, 170, 630)  # xBEN-like: mostly exact at 10 m
    s = BalancedScaleSampler(lo, hi, window_size=window, exact_ratio=0.25, min_scale_bins=2)
    windows, flat = _check(lo, hi, s, math.ceil(0.25 * window))
    assert len(windows) == math.ceil(len(lo) / window)
    for w in windows:
        assert len({scale_bin(lo[i], hi[i]) for i in w}) >= 2
    # only the last window is topped up, and only with exact-GSD samples
    repeats = len(flat) - len(set(flat))
    assert repeats == len(windows) * window - len(lo) < window
    seen, dup = set(), []
    for i in flat:
        (dup if i in seen else seen).add(i) if i not in seen else dup.append(i)
    assert all(lo[i] == hi[i] for i in dup)


def test_range_samples_are_all_drawn_when_they_dominate():
    lo, hi = _corpus(300, 20, 700)  # range-dominated, as in GeoLLaVA-8K alone
    s = BalancedScaleSampler(lo, hi, window_size=16)
    _, flat = _check(lo, hi, s, 4)
    assert sum(hi[i] > lo[i] for i in set(flat)) == 700


def test_scarce_exact_samples_are_redrawn_without_dropping_the_rest():
    lo, hi = _corpus(4, 4, 392)
    s = BalancedScaleSampler(lo, hi, window_size=16, exact_ratio=0.25)
    windows, flat = _check(lo, hi, s, 4)
    assert len(windows) == math.ceil(392 / 12)  # 12 free slots per window


@pytest.mark.parametrize("seed", range(25))
def test_coverage_and_quota_hold_for_random_corpora(seed):
    rng = random.Random(seed)
    n_c, n_f, n_r = rng.randint(0, 300), rng.randint(0, 60), rng.randint(0, 300)
    if n_c + n_f + n_r == 0:
        n_c = 5
    lo, hi = _corpus(n_c, n_f, n_r, seed)
    window = rng.choice([1, 2, 4, 8, 32, 64])
    ratio = rng.choice([0.0, 0.25, 0.5, 0.9])
    s = BalancedScaleSampler(lo, hi, window_size=window, exact_ratio=ratio, seed=seed)
    need = s.exact_per_window if (n_c + n_f) else 0
    _check(lo, hi, s, need)


def test_cost_aware_dealing_groups_similar_samples_without_changing_windows():
    lo, hi = _corpus(3540, 170, 630)
    costs = [20.0 if l == 10.0 else 3000.0 for l in lo]  # tiny 10 m patches vs large scenes
    plain = BalancedScaleSampler(lo, hi, window_size=64, seed=3)
    dealt = BalancedScaleSampler(lo, hi, window_size=64, seed=3, costs=costs, group_size=4)
    a, b = plain.build_windows(), dealt.build_windows()
    assert [sorted(w) for w in a] == [sorted(w) for w in b]  # same samples per optimizer step

    def mixed_groups(windows):
        n = 0
        for w in windows:
            for k in range(0, len(w), 4):
                kinds = {costs[i] for i in w[k : k + 4]}
                n += len(kinds) > 1
        return n

    # at most one mixed group per window once samples are dealt by cost
    assert mixed_groups(b) <= len(b) < mixed_groups(a) / 5


def test_deterministic_per_epoch_and_reshuffled_across_epochs():
    lo, hi = _corpus(200, 50, 150)
    a = BalancedScaleSampler(lo, hi, window_size=16, seed=7)
    b = BalancedScaleSampler(lo, hi, window_size=16, seed=7)
    assert list(a) == list(b)
    b.set_epoch(1)
    assert list(a) != list(b)


def test_single_tier_corpus_does_not_hang():
    s = BalancedScaleSampler([10.0] * 100, [10.0] * 100, window_size=8)
    assert s.min_scale_bins == 1 and len(list(s)) == 104 and set(s) == set(range(100))


def test_no_exact_samples_at_all():
    s = BalancedScaleSampler([0.3] * 40, [0.8] * 40, window_size=8)
    assert s.exact_per_window == 0 and sorted(s) == list(range(40))
