"""BalancedScaleSampler (paper App. C.2).

Constraints are enforced per *window*: the set of samples that feeds one
optimizer step, i.e. ``per_device_batch * num_processes * grad_accum``
consecutive indices of the sampler stream. Each window

  * contains at least ``ceil(exact_ratio * window)`` exact-GSD samples, so
    SSE-U is supervised at every step, and
  * spans at least ``min_scale_bins`` distinct GSD tiers, so every update
    mixes gradients from different scale regimes.

Coverage: an epoch draws **every sample at least once**. The two pools are
depleted at the same relative rate; exact-GSD samples are re-drawn only to
fill the last window or when they are scarcer than ``exact_ratio``.

Cost-aware order: within a window the samples are dealt into groups of
``group_size`` (the samples all DDP ranks process at the same micro-step)
of similar ``cost`` (sequence length). Which samples make up an optimizer
step is unchanged, but ranks no longer idle while one of them works through
an 8k x 8k scene and the others hold 120 x 120 patches.

The stream depends only on ``seed + epoch``, so every DDP rank builds the same
order (the dataloader shards it) and a resumed run skips to the right position.
"""

from __future__ import annotations

import math
import random
from typing import Iterator, List, Optional, Sequence

from torch.utils.data import Sampler

from .gsd import scale_bin


class BalancedScaleSampler(Sampler[int]):
    def __init__(
        self,
        gsd_lo: Sequence[float],
        gsd_hi: Sequence[float],
        window_size: int,
        exact_ratio: float = 0.25,
        min_scale_bins: int = 2,
        seed: int = 42,
        costs: Optional[Sequence[float]] = None,
        group_size: int = 1,
        max_repair_tries: int = 64,
    ):
        n = len(gsd_lo)
        if n == 0:
            raise ValueError("empty dataset")
        self.n = n
        self.window_size = max(1, min(int(window_size), n))
        self.seed = seed
        self.epoch = 0
        self.max_repair_tries = max_repair_tries
        self.costs = None if costs is None else [float(c) for c in costs]
        self.group_size = max(1, int(group_size))

        self.is_exact = [bool(lo > 0 and hi == lo) for lo, hi in zip(gsd_lo, gsd_hi)]
        self.bins = [scale_bin(float(lo), float(hi)) for lo, hi in zip(gsd_lo, gsd_hi)]
        self.exact_pool = [i for i in range(n) if self.is_exact[i]]
        self.other_pool = [i for i in range(n) if not self.is_exact[i]]

        self.exact_per_window = math.ceil(exact_ratio * self.window_size) if self.exact_pool else 0
        if self.other_pool:
            # always leave room for the other samples, or they could never be drawn
            # (with a window of 1 the floor is therefore void)
            self.exact_per_window = min(self.exact_per_window, self.window_size - 1)
        known_bins = {b for b in self.bins if b >= 0}
        # Cannot ask for more tiers than the corpus (or a window) contains.
        self.min_scale_bins = min(min_scale_bins, len(known_bins), self.window_size)
        self._plan = self._make_plan()
        self.num_windows = len(self._plan)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_windows * self.window_size

    # ------------------------------------------------------------------ #
    def _n_bins(self, window: List[int]) -> int:
        return len({self.bins[i] for i in window if self.bins[i] >= 0})

    def _make_plan(self) -> List[tuple]:
        """How many fresh exact / other samples each window takes.

        Depends on the pool sizes only, so the epoch length is known up front.
        Windows are added until both pools are empty, which is what guarantees
        that every sample is drawn."""
        w, quota = self.window_size, self.exact_per_window
        e_left, o_left = len(self.exact_pool), len(self.other_pool)
        planned = math.ceil(self.n / w)
        if quota < w:  # room that the exact-GSD floor leaves for the other samples
            planned = max(planned, math.ceil(o_left / (w - quota)))
        plan: List[tuple] = []
        while e_left > 0 or o_left > 0:
            remaining = max(1, planned - len(plan))
            n_e = min(max(math.ceil(e_left / remaining), quota), w)
            n_o = min(w - n_e, o_left)
            take_e = min(n_e, e_left)
            plan.append((take_e, n_o))
            e_left -= take_e
            o_left -= n_o
        return plan

    def build_windows(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        exact, other = list(self.exact_pool), list(self.other_pool)
        rng.shuffle(exact)
        rng.shuffle(other)
        e_ptr = o_ptr = 0
        w = self.window_size
        # samples re-drawn when a window cannot be filled with unseen ones
        refill = exact if exact else other

        windows: List[List[int]] = []
        for take_e, take_o in self._plan:
            window = exact[e_ptr : e_ptr + take_e] + other[o_ptr : o_ptr + take_o]
            e_ptr += take_e
            o_ptr += take_o
            if len(window) < w:
                have = set(window)
                extra = [i for i in rng.sample(refill, len(refill)) if i not in have]
                while len(extra) < w - len(window):
                    extra += rng.sample(refill, len(refill))
                window.extend(extra[: w - len(window)])
            windows.append(window)

        if self.min_scale_bins > 1 and len(windows) > 1:
            self._repair_diversity(windows, rng)
        return [self._deal(window, rng) for window in windows]

    def _deal(self, window: List[int], rng: random.Random) -> List[int]:
        """Order a window so that each micro-step group holds similar-cost samples."""
        rng.shuffle(window)
        g = self.group_size
        if self.costs is None or g <= 1:
            return window
        ordered = sorted(window, key=lambda i: self.costs[i], reverse=True)  # stable: ties stay shuffled
        groups = [ordered[i : i + g] for i in range(0, len(ordered), g)]
        for group in groups:
            rng.shuffle(group)  # no rank is always handed the largest sample
        rng.shuffle(groups)
        return [i for group in groups for i in group]

    def _repair_diversity(self, windows: List[List[int]], rng: random.Random) -> None:
        """Swap same-kind samples between windows until each spans enough tiers."""
        for wi, window in enumerate(windows):
            tries = 0
            while self._n_bins(window) < self.min_scale_bins and tries < self.max_repair_tries:
                tries += 1
                wj = rng.randrange(len(windows))
                if wj == wi:
                    continue
                donor = windows[wj]
                have = {self.bins[i] for i in window}
                # a donor sample from a tier this window lacks ...
                cands = [p for p, i in enumerate(donor) if self.bins[i] >= 0 and self.bins[i] not in have]
                if not cands:
                    continue
                dp = rng.choice(cands)
                # ... traded for a sample of the same kind, to keep both exact quotas
                kind = self.is_exact[donor[dp]]
                mine = [p for p, i in enumerate(window) if self.is_exact[i] == kind]
                if not mine:
                    continue
                mp = rng.choice(mine)
                donor_before = self._n_bins(donor)
                window[mp], donor[dp] = donor[dp], window[mp]
                if self._n_bins(donor) < min(self.min_scale_bins, donor_before):
                    window[mp], donor[dp] = donor[dp], window[mp]  # would break the donor: undo

    def __iter__(self) -> Iterator[int]:
        for window in self.build_windows():
            yield from window
