"""BalancedScaleSampler (paper App. C.2).

Constraints are enforced per *window*: the set of samples that feeds one
optimizer step, i.e. ``per_device_batch * num_processes * grad_accum``
consecutive indices of the sampler stream. Each window

  * contains at least ``ceil(exact_ratio * window)`` exact-GSD samples, so
    SSE-U is supervised at every step, and
  * spans at least ``min_scale_bins`` distinct GSD tiers, so every update
    mixes gradients from different scale regimes.

An epoch is one pass over the data: each sample is drawn once, the two pools
are depleted at the same relative rate, and only when exact-GSD samples are
scarcer than ``exact_ratio`` are they re-drawn. The stream depends only on
``seed + epoch``, so every DDP rank builds the same order (the dataloader
shards it) and a resumed run skips to the right position.
"""

from __future__ import annotations

import math
import random
from typing import Iterator, List, Sequence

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

        self.is_exact = [bool(lo > 0 and hi == lo) for lo, hi in zip(gsd_lo, gsd_hi)]
        self.bins = [scale_bin(float(lo), float(hi)) for lo, hi in zip(gsd_lo, gsd_hi)]
        self.exact_pool = [i for i in range(n) if self.is_exact[i]]
        self.other_pool = [i for i in range(n) if not self.is_exact[i]]

        self.exact_per_window = math.ceil(exact_ratio * self.window_size) if self.exact_pool else 0
        known_bins = {b for b in self.bins if b >= 0}
        # Cannot ask for more tiers than the corpus (or a window) contains.
        self.min_scale_bins = min(min_scale_bins, len(known_bins), self.window_size)
        self.num_windows = n // self.window_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_windows * self.window_size

    # ------------------------------------------------------------------ #
    def _n_bins(self, window: List[int]) -> int:
        return len({self.bins[i] for i in window if self.bins[i] >= 0})

    def build_windows(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        exact, other = list(self.exact_pool), list(self.other_pool)
        rng.shuffle(exact)
        rng.shuffle(other)
        e_ptr = o_ptr = 0
        w = self.window_size

        windows: List[List[int]] = []
        for k in range(self.num_windows):
            remaining = self.num_windows - k
            e_left, o_left = len(exact) - e_ptr, len(other) - o_ptr
            # proportional share, lifted to the exact-GSD floor
            n_e = max(round(e_left / remaining), self.exact_per_window)
            n_e = min(n_e, w)
            n_o = min(w - n_e, o_left)
            n_e = w - n_o
            window: List[int] = []
            for _ in range(n_e):
                if e_ptr >= len(exact):  # exact samples are scarce: re-draw them
                    rng.shuffle(exact)
                    e_ptr = 0
                window.append(exact[e_ptr])
                e_ptr += 1
            window.extend(other[o_ptr : o_ptr + n_o])
            o_ptr += n_o
            windows.append(window)

        if self.min_scale_bins > 1 and len(windows) > 1:
            self._repair_diversity(windows, rng)
        for window in windows:
            rng.shuffle(window)
        return windows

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
