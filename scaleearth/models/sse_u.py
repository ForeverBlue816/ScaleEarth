"""SSE-U: heteroscedastic scale estimation head (paper Sec. 3.2, Eq. 2-3).

Predicts a Gaussian over ``s = log10(GSD)`` from a pooled ViT feature:

    z = GELU(W LN(f)),   mu = W_mu z,   log sigma^2 = W_sigma z

``log sigma^2`` is clamped to [-10, 4] (sigma in [6.7e-3, 7.4] in log10-GSD):
the lower bound keeps the NLL gradient finite on easy samples, the upper bound
stays permissive so the head can express uncertainty on out-of-distribution
inputs. The predicted sigma drives the inference-time fallback (Eq. 5).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

LOG_VAR_MIN = -10.0
LOG_VAR_MAX = 4.0


class ScaleEstimationHeadU(nn.Module):
    def __init__(self, vit_hidden_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(vit_hidden_dim),
            nn.Linear(vit_hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.log_var_head = nn.Linear(hidden_dim, 1)

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``pooled``: ``[B, D]`` image-level features (or ``[B, N, D]`` tokens,
        which are mean-pooled). Returns ``(mu, log_var)``, both ``[B]`` float32."""
        if pooled.dim() == 3:
            pooled = pooled.mean(dim=1)
        z = self.shared(pooled.to(self.mu_head.weight.dtype))
        mu = self.mu_head(z).squeeze(-1)
        log_var = self.log_var_head(z).squeeze(-1).clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        return mu, log_var


def gaussian_nll(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Eq. 3: mean over the exact-GSD subset of 0.5 * [(s - mu)^2 / sigma^2 + log sigma^2].

    Returns a graph-connected zero when the mask is empty, so the SSE-U
    parameters always take part in the backward pass.
    """
    if not bool(mask.any()):
        return (mu.sum() + log_var.sum()) * 0.0
    diff2 = (target[mask] - mu[mask]) ** 2
    lv = log_var[mask]
    return (0.5 * (diff2 * torch.exp(-lv) + lv)).mean()
