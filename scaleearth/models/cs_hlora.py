"""CS-HLoRA: continuous scale-conditioned LoRA (paper Sec. 3.2, Eq. 1).

    standard LoRA :  dW    = (alpha_lora / r) * B A
    CS-HLoRA      :  dW(s) = (alpha_lora / r) * B diag(h(s)) A
                     h_k(s) = sigmoid(alpha * (tau_k - s)),   s = log10(GSD)

``tau`` holds one learnable activation threshold per rank dimension and
``alpha`` one learnable sharpness scalar per adapted projection. The rank
dimensions are initialised in three nested groups (object / structure /
semantic) so that coarser imagery progressively switches off fine-scale ranks.

Trainable parameters are kept in float32 even when the frozen backbone is
bf16: at bf16 precision an AdamW update of 1e-4 on tau = 1.0 or 4.0 rounds to
zero, which would silently freeze the thresholds. Weights are cast to the
activation dtype on the fly.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# LLM projections adapted in the paper: attention q/k/v/o and FFN gate/up/down.
DEFAULT_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)

# Rank-64 default: object ranks 0-10, structure ranks 11-31, semantic 32-63.
DEFAULT_TAU_GROUP_SIZES = (11, 21, 32)
# log10(GSD) cut-offs: 1 m, 10 m, 10 km (always on).
DEFAULT_TAU_INIT = (0.0, 1.0, 4.0)
DEFAULT_ALPHA_INIT = 5.0


def build_tau_init(
    rank: int,
    tau_values: Sequence[float] = DEFAULT_TAU_INIT,
    group_sizes: Sequence[int] = DEFAULT_TAU_GROUP_SIZES,
) -> torch.Tensor:
    """Per-rank threshold initialisation.

    ``group_sizes`` are given for the reference rank ``sum(group_sizes)`` and
    are rescaled proportionally for other ranks (the last group takes the
    remainder), so the object/structure/semantic split is preserved.
    """
    if len(tau_values) != len(group_sizes):
        raise ValueError("tau_values and group_sizes must have the same length")
    ref = sum(group_sizes)
    tau = torch.empty(rank)
    start = 0
    for i, (value, size) in enumerate(zip(tau_values, group_sizes)):
        if i == len(group_sizes) - 1:
            end = rank
        else:
            end = min(rank, start + max(1, round(size * rank / ref)))
        tau[start:end] = float(value)
        start = end
    return tau


def group_slices(rank: int, group_sizes: Sequence[int] = DEFAULT_TAU_GROUP_SIZES) -> List[slice]:
    """Slices of the rank dimension belonging to each scale group."""
    ref = sum(group_sizes)
    out, start = [], 0
    for i, size in enumerate(group_sizes):
        end = rank if i == len(group_sizes) - 1 else min(rank, start + max(1, round(size * rank / ref)))
        out.append(slice(start, end))
        start = end
    return out


class GateState:
    """Shared holder for the effective scale ``s = log10(GSD)`` of the batch.

    Every CS-HLoRA layer of a model points at the same instance, so the scale
    is set once per forward pass. ``s`` is a ``[batch]`` tensor (it may carry
    a graph back to SSE-U) or ``None``, in which case the adapter behaves like
    a plain ungated LoRA.
    """

    __slots__ = ("s",)

    def __init__(self) -> None:
        self.s: Optional[torch.Tensor] = None


class CSHLoRA(nn.Module):
    """The low-rank update with a GSD-driven diagonal gate."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        tau_init: Optional[torch.Tensor] = None,
        alpha_init: float = DEFAULT_ALPHA_INIT,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = lora_alpha / rank

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        if tau_init is None:
            tau_init = build_tau_init(rank)
        if tau_init.shape != (rank,):
            raise ValueError(f"tau_init must have shape ({rank},), got {tuple(tau_init.shape)}")
        self.tau = nn.Parameter(tau_init.clone().float())
        self.alpha_sharpness = nn.Parameter(torch.tensor(float(alpha_init)))
        # Anchor for the init-anchored weight decay on tau (not saved: it is
        # rebuilt from the config when the adapter is re-created).
        self.register_buffer("tau_anchor", tau_init.clone().float(), persistent=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def gate(self, s: torch.Tensor) -> torch.Tensor:
        """h(s) for ``s`` of shape ``[batch]`` (log10 GSD) -> ``[batch, rank]``."""
        s = s.to(device=self.tau.device, dtype=torch.float32).unsqueeze(-1)
        return torch.sigmoid(self.alpha_sharpness.float() * (self.tau.float().unsqueeze(0) - s))

    def forward(self, x: torch.Tensor, s: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.linear(self.lora_dropout(x), self.lora_A.weight.to(x.dtype))
        if s is not None:
            g = self.gate(s)
            if g.shape[0] != h.shape[0]:
                # generation may expand the batch (beams / num_return_sequences)
                if h.shape[0] % g.shape[0] != 0:
                    raise ValueError(
                        f"scale batch {g.shape[0]} does not match activation batch {h.shape[0]}"
                    )
                g = g.repeat_interleave(h.shape[0] // g.shape[0], dim=0)
            g = g.to(h.dtype).view(h.shape[0], *([1] * (h.dim() - 2)), self.rank)
            h = h * g
        return F.linear(h, self.lora_B.weight.to(h.dtype)) * self.scaling


class CSHLoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a parallel CS-HLoRA branch."""

    def __init__(self, original_linear: nn.Linear, state: GateState, **cshlora_kwargs):
        super().__init__()
        self.original_linear = original_linear
        for p in self.original_linear.parameters():
            p.requires_grad = False
        self.cshlora = CSHLoRA(
            original_linear.in_features, original_linear.out_features, **cshlora_kwargs
        ).to(original_linear.weight.device)
        # Bypass nn.Module.__setattr__: the state is plain shared Python state.
        object.__setattr__(self, "_gate_state", state)

    @property
    def weight(self) -> torch.Tensor:  # some HF utilities peek at `.weight`
        return self.original_linear.weight

    @property
    def in_features(self) -> int:
        return self.original_linear.in_features

    @property
    def out_features(self) -> int:
        return self.original_linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original_linear(x) + self.cshlora(x, self._gate_state.s)


def inject_cshlora(
    model: nn.Module,
    state: GateState,
    target_modules: Iterable[str] = DEFAULT_TARGET_MODULES,
    rank: int = 64,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    tau_values: Sequence[float] = DEFAULT_TAU_INIT,
    tau_group_sizes: Sequence[int] = DEFAULT_TAU_GROUP_SIZES,
    alpha_init: float = DEFAULT_ALPHA_INIT,
    scope: str = "language_model",
) -> int:
    """Wrap every target projection of the LLM blocks with CS-HLoRA.

    Only modules whose dotted name contains ``scope`` are touched, so the ViT
    and the projector stay untouched (the paper does not adapt the ViT: SSE-U
    reads its features, and gating them with their own estimate would be
    circular). Returns the number of wrapped layers.
    """
    targets = set(target_modules)
    tau_init = build_tau_init(rank, tau_values, tau_group_sizes)
    todo = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.split(".")[-1] in targets
        and f"{scope}." in f"{name}."
    ]
    for name in todo:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = CSHLoRALinear(
            getattr(parent, child),
            state,
            rank=rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            tau_init=tau_init,
            alpha_init=alpha_init,
        )
        setattr(parent, child, wrapped)
    if not todo:
        raise RuntimeError(
            f"No nn.Linear named {sorted(targets)} found under '{scope}'. "
            "Is this a Qwen3-VL model?"
        )
    return len(todo)


def cshlora_layers(model: nn.Module) -> Dict[str, CSHLoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, CSHLoRALinear)}


def cshlora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Adapter-only weights, keyed ``<layer>.cshlora.<param>``."""
    out = {}
    for name, layer in cshlora_layers(model).items():
        for pname, p in layer.cshlora.named_parameters():
            out[f"{name}.cshlora.{pname}"] = p.detach().float().cpu()
    return out


def load_cshlora_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    """Load adapter-only weights; every adapter parameter must be present."""
    params = {}
    for name, layer in cshlora_layers(model).items():
        for pname, p in layer.cshlora.named_parameters():
            params[f"{name}.cshlora.{pname}"] = p
    missing = sorted(set(params) - set(state))
    unexpected = sorted(set(state) - set(params))
    if missing or unexpected:
        raise KeyError(
            f"CS-HLoRA checkpoint mismatch: {len(missing)} missing (e.g. {missing[:2]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:2]})"
        )
    with torch.no_grad():
        for key, p in params.items():
            p.copy_(state[key].to(device=p.device, dtype=p.dtype))
