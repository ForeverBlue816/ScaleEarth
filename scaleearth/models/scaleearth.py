"""ScaleEarth model: a frozen Qwen3-VL backbone + CS-HLoRA + SSE-U.

One forward pass does everything (paper Sec. 3.2-3.3):

  1. the frozen ViT encodes the image once; forward hooks pool the pre-merger
     patch tokens of the third-last and second-last ViT blocks,
  2. SSE-U turns the pooled feature into (mu, log sigma^2) over s = log10(GSD),
  3. the effective scale s_eff is resolved per sample (metadata / range /
     SSE-U estimate / fallback) and written to the shared gate state,
  4. the LLM blocks run under the scale-conditioned CS-HLoRA adapters,
  5. L = L_VLM(s_eff) + lambda_gsd * L_nll.

Steps 2-3 happen inside a hook that fires when the vision tower returns, i.e.
before the first LLM block, so the ViT is never run twice and the whole
computation lives inside ``forward`` (which keeps DDP happy).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.utils import ModelOutput

from .cs_hlora import (
    DEFAULT_ALPHA_INIT,
    DEFAULT_TARGET_MODULES,
    DEFAULT_TAU_GROUP_SIZES,
    DEFAULT_TAU_INIT,
    CSHLoRA,
    GateState,
    cshlora_layers,
    cshlora_state_dict,
    inject_cshlora,
    load_cshlora_state_dict,
)
from .sse_u import ScaleEstimationHeadU, gaussian_nll, interval_nll

IGNORE_INDEX = -100

ADAPTER_FILE = "cshlora_adapters.safetensors"
SSE_FILE = "sse_u.safetensors"
CONFIG_FILE = "scaleearth_config.json"

# Which branch produced the effective scale of a sample.
SOURCE_METADATA, SOURCE_SSE, SOURCE_FALLBACK = 0, 1, 2
SOURCE_NAMES = ("metadata", "sse", "fallback")


@dataclass
class ScaleEarthConfig:
    # CS-HLoRA
    rank: int = 64
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    target_modules: Tuple[str, ...] = DEFAULT_TARGET_MODULES
    tau_init: Tuple[float, ...] = DEFAULT_TAU_INIT
    tau_group_sizes: Tuple[int, ...] = DEFAULT_TAU_GROUP_SIZES
    alpha_init: float = DEFAULT_ALPHA_INIT
    # SSE-U
    vit_hidden_dim: int = 0  # filled from the backbone
    sse_hidden_dim: int = 256
    sse_layers: Tuple[int, ...] = (-3, -2)  # ViT blocks whose tokens are pooled
    # Training-time scale routing
    p_e2e: float = 0.2  # prob. of replacing an exact GSD by the SSE-U estimate
    grad_through_gate: bool = True  # let L_VLM reach SSE-U through the gate
    # Inference-time resolver (Eq. 5)
    sigma_threshold: float = 0.3
    fallback_gsd: float = 1.0
    # Sanity range for s = log10(GSD) fed to the gate (1 cm .. 1 km)
    s_min: float = -2.0
    s_max: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScaleEarthConfig":
        known = {f for f in cls.__dataclass_fields__}
        d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in known}
        return cls(**d)


@dataclass
class ScaleEarthOutput(ModelOutput):
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    vlm_loss: Optional[torch.Tensor] = None
    gsd_nll: Optional[torch.Tensor] = None
    range_nll: Optional[torch.Tensor] = None
    sse_mu: Optional[torch.Tensor] = None
    sse_log_var: Optional[torch.Tensor] = None
    s_eff: Optional[torch.Tensor] = None
    scale_source: Optional[torch.Tensor] = None
    exact_mask: Optional[torch.Tensor] = None
    range_mask: Optional[torch.Tensor] = None


@dataclass
class _ScaleContext:
    """Per-forward scratch state shared between ``forward`` and the ViT hooks."""

    gsd_lo: torch.Tensor
    gsd_hi: torch.Tensor
    image_counts: Optional[torch.Tensor]
    mu: Optional[torch.Tensor] = None
    log_var: Optional[torch.Tensor] = None
    s_eff: Optional[torch.Tensor] = None
    source: Optional[torch.Tensor] = None
    visual_done: bool = False
    # running ViT feature pooling
    tokens_per_image: Optional[List[int]] = None
    feat_sum: Optional[torch.Tensor] = None
    feat_n: int = 0


class ScaleEarthModel(nn.Module):
    # Tell the HF Trainer that the loss is a plain per-batch mean. Without this
    # it sees `**kwargs` in forward, assumes the model normalises by
    # `num_items_in_batch`, and stops dividing the loss by
    # gradient_accumulation_steps (so every update would hit the grad clip).
    accepts_loss_kwargs = False

    def __init__(self, base: nn.Module, config: Optional[ScaleEarthConfig] = None):
        super().__init__()
        config = config or ScaleEarthConfig()
        self.base = base
        self.se_config = config

        visual = self.visual
        config.vit_hidden_dim = int(base.config.vision_config.hidden_size)

        for p in self.base.parameters():
            p.requires_grad = False

        object.__setattr__(self, "gate_state", GateState())
        n = inject_cshlora(
            self.base,
            self.gate_state,
            target_modules=config.target_modules,
            rank=config.rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            tau_values=config.tau_init,
            tau_group_sizes=config.tau_group_sizes,
            alpha_init=config.alpha_init,
        )
        self.num_adapted_layers = n

        self.sse_head = ScaleEstimationHeadU(config.vit_hidden_dim, config.sse_hidden_dim)
        self.sse_head.to(next(visual.parameters()).device)

        # SSE-U loss weight; the trainer updates it following the schedule.
        self.lambda_gsd = 0.1
        # Weight of the interval likelihood on range-annotated samples
        # (0 = paper behaviour: only exact-GSD samples supervise SSE-U).
        self.range_nll_weight = 0.0
        # Gradient checkpointing only pays off on long sequences. Shorter ones
        # skip it (no recomputation in backward); 0 = always checkpoint.
        self.checkpoint_min_tokens = 0
        self._ckpt_layers: List[nn.Module] = []

        object.__setattr__(self, "_ctx", None)
        self.last_scale_info: Optional[Dict[str, Any]] = None
        self._register_hooks()

    # ------------------------------------------------------------------ #
    # Plumbing expected by HF Trainer / generation utilities
    # ------------------------------------------------------------------ #
    @property
    def config(self):
        return self.base.config

    @property
    def visual(self) -> nn.Module:
        return self.base.model.visual

    @property
    def device(self) -> torch.device:
        return next(self.base.parameters()).device

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        # Non-reentrant checkpointing keeps the real autograd graph, which is
        # required because (a) the frozen backbone means no layer input
        # requires grad and (b) the gate reads a tensor captured by closure
        # that may carry gradients back to SSE-U.
        kwargs = dict(gradient_checkpointing_kwargs or {})
        kwargs["use_reentrant"] = False
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        # The ViT is frozen and its input needs no gradient: nothing to checkpoint.
        for m in self.visual.modules():
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = False
        self._ckpt_layers = [
            m for m in self.base.model.language_model.modules() if hasattr(m, "gradient_checkpointing")
        ]

    def gradient_checkpointing_disable(self):
        self.base.gradient_checkpointing_disable()
        self._ckpt_layers = []

    def _set_checkpointing_for(self, seq_len: int) -> None:
        if self._ckpt_layers and self.checkpoint_min_tokens > 0:
            use = seq_len >= self.checkpoint_min_tokens
            if self._ckpt_layers[0].gradient_checkpointing != use:
                for m in self._ckpt_layers:
                    m.gradient_checkpointing = use

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def gate_parameters(self) -> Dict[str, List[nn.Parameter]]:
        taus, alphas = [], []
        for layer in cshlora_layers(self.base).values():
            taus.append(layer.cshlora.tau)
            alphas.append(layer.cshlora.alpha_sharpness)
        return {"tau": taus, "alpha": alphas}

    def cshlora_modules(self) -> Dict[str, CSHLoRA]:
        return {n: l.cshlora for n, l in cshlora_layers(self.base).items()}

    # ------------------------------------------------------------------ #
    # ViT hooks: pool features -> SSE-U -> effective scale -> gate state
    # ------------------------------------------------------------------ #
    def _register_hooks(self) -> None:
        visual = self.visual
        blocks = visual.blocks
        n = len(blocks)
        self._sse_block_ids = sorted({i % n for i in self.se_config.sse_layers})
        for i in self._sse_block_ids:
            blocks[i].register_forward_hook(self._block_hook)
        visual.register_forward_pre_hook(self._visual_pre_hook, with_kwargs=True)
        visual.register_forward_hook(self._visual_post_hook)

    def _visual_pre_hook(self, module, args, kwargs):
        ctx = self._ctx
        if ctx is None or ctx.visual_done:
            return None
        grid = kwargs.get("grid_thw")
        if grid is None and len(args) > 1:
            grid = args[1]
        # pre-merger patch tokens per image: t * h * w
        ctx.tokens_per_image = (grid[:, 0] * grid[:, 1] * grid[:, 2]).tolist()
        ctx.feat_sum, ctx.feat_n = None, 0
        return None

    def _block_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None or ctx.visual_done or ctx.tokens_per_image is None:
            return None
        hidden = output[0] if isinstance(output, tuple) else output
        chunks = hidden.detach().split(ctx.tokens_per_image, dim=0)
        pooled = torch.stack([c.float().mean(dim=0) for c in chunks])  # [n_images, D]
        ctx.feat_sum = pooled if ctx.feat_sum is None else ctx.feat_sum + pooled
        ctx.feat_n += 1
        return None

    def _visual_post_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None or ctx.visual_done or ctx.feat_sum is None:
            return None
        image_feats = ctx.feat_sum / ctx.feat_n
        tokens = torch.tensor(ctx.tokens_per_image, device=image_feats.device, dtype=torch.float32)
        ctx.feat_sum, ctx.tokens_per_image = None, None
        ctx.visual_done = True
        self._on_image_features(ctx, image_feats, tokens)
        return None

    def _on_image_features(self, ctx: _ScaleContext, image_feats: torch.Tensor, tokens: torch.Tensor):
        n_images = image_feats.shape[0]
        batch = ctx.gsd_lo.shape[0]
        counts = ctx.image_counts
        if counts is None:
            # Equal number of images per sample. This also covers generation
            # with an expanded batch (beams): the copies pool to the same feature.
            if n_images % batch != 0:
                raise ValueError(
                    f"{n_images} images for a batch of {batch}: pass `image_counts` "
                    "(number of images per sample) for multi-image batches."
                )
            counts = torch.full((batch,), n_images // batch, dtype=torch.long)
        elif int(counts.sum()) != n_images:
            if n_images % max(int(counts.sum()), 1) != 0:
                raise ValueError(f"image_counts sums to {int(counts.sum())} but the ViT saw {n_images} images")
            # generation expanded the batch (beams / num_return_sequences)
            k = n_images // int(counts.sum())
            counts = counts.repeat_interleave(k)
            ctx.gsd_lo = ctx.gsd_lo.repeat_interleave(k)
            ctx.gsd_hi = ctx.gsd_hi.repeat_interleave(k)

        # token-weighted mean over the images of each sample
        counts = counts.to(image_feats.device)
        sample_idx = torch.repeat_interleave(torch.arange(counts.shape[0], device=image_feats.device), counts)
        dim = image_feats.shape[1]
        feat = torch.zeros(counts.shape[0], dim, device=image_feats.device)
        weight = torch.zeros(counts.shape[0], device=image_feats.device)
        feat.index_add_(0, sample_idx, image_feats * tokens.unsqueeze(1))
        weight.index_add_(0, sample_idx, tokens)
        has_image = weight > 0
        feat = feat / weight.clamp_min(1.0).unsqueeze(1)

        head_device = self.sse_head.mu_head.weight.device
        # SSE-U is a tiny float32 regressor: keep it out of bf16 autocast.
        with torch.autocast(device_type=head_device.type, enabled=False):
            mu, log_var = self.sse_head(feat.to(head_device))
        ctx.mu, ctx.log_var = mu, log_var
        self._resolve_scale(ctx, mu, log_var, has_image.to(head_device))

    def _resolve_scale(
        self,
        ctx: _ScaleContext,
        mu: Optional[torch.Tensor],
        log_var: Optional[torch.Tensor],
        has_image: Optional[torch.Tensor],
    ) -> None:
        """Three-state effective scale (training) / Eq. 5 resolver (inference)."""
        cfg = self.se_config
        device = mu.device if mu is not None else ctx.gsd_lo.device
        lo = ctx.gsd_lo.to(device=device, dtype=torch.float32)
        hi = ctx.gsd_hi.to(device=device, dtype=torch.float32)
        batch = lo.shape[0]

        exact = (lo > 0) & (hi <= lo)
        ranged = (lo > 0) & (hi > lo)
        unknown = ~(exact | ranged)
        log_lo = torch.log10(lo.clamp_min(1e-6))
        log_hi = torch.log10(hi.clamp_min(1e-6))
        fallback = torch.full((batch,), math.log10(cfg.fallback_gsd), device=device)

        if mu is None:
            has_image = torch.zeros(batch, dtype=torch.bool, device=device)
            mu_gate = fallback
            sigma = torch.full((batch,), float("inf"), device=device)
        else:
            mu_gate = mu if (self.training and cfg.grad_through_gate) else mu.detach()
            mu_gate = mu_gate.clamp(cfg.s_min, cfg.s_max)
            sigma = torch.exp(0.5 * log_var.detach())

        source = torch.full((batch,), SOURCE_METADATA, dtype=torch.long, device=device)
        if self.training:
            # exact -> true scale (or the SSE-U estimate with prob. p_e2e);
            # range -> uniform draw in log-space; unknown -> SSE-U estimate.
            u = torch.rand(batch, device=device)
            s_range = log_lo + u * (log_hi - log_lo)
            use_sse = exact & has_image & (torch.rand(batch, device=device) < cfg.p_e2e)
            sse_for_unknown = unknown & has_image
            s = torch.where(ranged, s_range, log_lo)
            s = torch.where(unknown, fallback, s)
            s = torch.where(use_sse | sse_for_unknown, mu_gate, s)
            source[use_sse | sse_for_unknown] = SOURCE_SSE
            source[unknown & ~has_image] = SOURCE_FALLBACK
        else:
            # metadata if given; else SSE-U if confident; else the neutral anchor.
            confident = unknown & has_image & (sigma < cfg.sigma_threshold)
            s = torch.where(ranged, 0.5 * (log_lo + log_hi), log_lo)
            s = torch.where(unknown, fallback, s)
            s = torch.where(confident, mu_gate, s)
            source[confident] = SOURCE_SSE
            source[unknown & ~confident] = SOURCE_FALLBACK

        ctx.s_eff = s
        ctx.source = source
        self.gate_state.s = s

    def _begin(self, batch: int, device, gsd_lo, gsd_hi, image_counts) -> _ScaleContext:
        if gsd_lo is None:
            gsd_lo = torch.full((batch,), -1.0)
        if gsd_hi is None:
            gsd_hi = gsd_lo.clone()
        ctx = _ScaleContext(
            gsd_lo=gsd_lo.to(device=device, dtype=torch.float32),
            gsd_hi=gsd_hi.to(device=device, dtype=torch.float32),
            image_counts=image_counts,
        )
        object.__setattr__(self, "_ctx", ctx)
        # Default scale for text-only batches; the ViT hook overrides it.
        self._resolve_scale(ctx, None, None, None)
        return ctx

    def _end(self) -> None:
        object.__setattr__(self, "_ctx", None)

    # ------------------------------------------------------------------ #
    # Forward / loss
    # ------------------------------------------------------------------ #
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        gsd_lo: Optional[torch.Tensor] = None,
        gsd_hi: Optional[torch.Tensor] = None,
        image_counts: Optional[torch.LongTensor] = None,
        source_ids: Optional[torch.LongTensor] = None,  # bookkeeping only
        **kwargs,
    ) -> ScaleEarthOutput:
        """``gsd_lo`` / ``gsd_hi`` are per-sample GSDs in metres: equal for an
        exact GSD, lo < hi for a range, <= 0 for unknown."""
        batch = input_ids.shape[0]
        if self.training:
            self._set_checkpointing_for(input_ids.shape[1])
        ctx = self._begin(batch, input_ids.device, gsd_lo, gsd_hi, image_counts)
        try:
            outputs = self.base.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                **kwargs,
            )
        finally:
            # The gate state is kept on purpose: checkpointed LLM blocks are
            # re-run during backward and must see the same scale.
            self._end()
        hidden = outputs[0]

        mu, log_var = ctx.mu, ctx.log_var
        if labels is None:
            return ScaleEarthOutput(
                logits=self.base.lm_head(hidden),
                sse_mu=None if mu is None else mu.detach(),
                sse_log_var=None if log_var is None else log_var.detach(),
                s_eff=ctx.s_eff.detach(),
                scale_source=ctx.source,
            )

        vlm_loss = self._lm_loss(hidden, labels)

        exact = (ctx.gsd_lo > 0) & (ctx.gsd_hi <= ctx.gsd_lo)
        ranged = (ctx.gsd_lo > 0) & (ctx.gsd_hi > ctx.gsd_lo)
        range_nll = None
        if mu is None:
            # text-only batch: keep SSE-U in the graph so DDP sees every parameter
            sse_loss = nll = sum(p.sum() for p in self.sse_head.parameters()) * 0.0
            exact, ranged = torch.zeros_like(exact), torch.zeros_like(ranged)
        else:
            log_lo = torch.log10(ctx.gsd_lo.clamp_min(1e-6)).to(mu.device)
            log_hi = torch.log10(ctx.gsd_hi.clamp_min(1e-6)).to(mu.device)
            exact, ranged = exact.to(mu.device), ranged.to(mu.device)
            sse_loss = nll = gaussian_nll(mu, log_var, log_lo, exact)
            if self.range_nll_weight > 0:
                range_nll = interval_nll(mu, log_var, log_lo, log_hi, ranged)
                n_e, n_r = int(exact.sum()), int(ranged.sum())
                if n_r > 0:  # mean over every supervised sample of the batch
                    sse_loss = (n_e * nll + self.range_nll_weight * n_r * range_nll) / (n_e + n_r)
        loss = vlm_loss + self.lambda_gsd * sse_loss.to(vlm_loss.device)

        return ScaleEarthOutput(
            loss=loss,
            vlm_loss=vlm_loss.detach(),
            gsd_nll=nll.detach(),
            range_nll=None if range_nll is None else range_nll.detach(),
            sse_mu=None if mu is None else mu.detach(),
            sse_log_var=None if log_var is None else log_var.detach(),
            s_eff=ctx.s_eff.detach(),
            scale_source=ctx.source,
            exact_mask=exact,
            range_mask=ranged,
        )

    def _lm_loss(self, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Token-level cross-entropy, identical to the HF causal-LM loss, but
        the LM head is only applied at supervised positions. With ~16k-token
        image prefixes this avoids materialising a [T, 152k] logit matrix."""
        shift_hidden = hidden[:, :-1]
        shift_labels = labels[:, 1:].to(hidden.device)
        keep = shift_labels != IGNORE_INDEX
        if not bool(keep.any()):
            return hidden.sum() * 0.0
        logits = self.base.lm_head(shift_hidden[keep])
        return F.cross_entropy(logits.float(), shift_labels[keep])

    # ------------------------------------------------------------------ #
    # Generation (scale-conditioned decoding, Sec. 3.3)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        gsd: Union[None, float, Sequence[float], torch.Tensor] = None,
        image_counts: Optional[torch.LongTensor] = None,
        **inputs,
    ) -> torch.Tensor:
        """``gsd``: metadata GSD in metres. ``None`` / <= 0 means unknown (the
        SSE-U estimate is used when confident, else the fallback); a float is
        applied to the whole batch; a ``[B]`` tensor gives one value per
        sample; a ``[B, 2]`` tensor gives per-sample ranges. The resolved
        scale is left in ``self.last_scale_info``."""
        if self.training:
            raise RuntimeError("call model.eval() before generate()")
        batch = inputs["input_ids"].shape[0]
        lo, hi = _as_lo_hi(gsd, batch)
        ctx = self._begin(batch, inputs["input_ids"].device, lo, hi, image_counts)
        try:
            out = self.base.generate(**inputs)
        finally:
            self._end()
            self.gate_state.s = None
        self.last_scale_info = _scale_info(ctx)
        return out

    @torch.no_grad()
    def estimate_scale(self, pixel_values, image_grid_thw, image_counts=None) -> Dict[str, Any]:
        """Run only the ViT + SSE-U and return the resolver's decision."""
        batch = image_grid_thw.shape[0] if image_counts is None else image_counts.shape[0]
        ctx = self._begin(batch, pixel_values.device, None, None, image_counts)
        try:
            self.base.model.get_image_features(pixel_values, image_grid_thw)
        finally:
            self._end()
            self.gate_state.s = None
        return _scale_info(ctx)

    # ------------------------------------------------------------------ #
    # Save / load (adapter + SSE-U only; the backbone is never re-saved)
    # ------------------------------------------------------------------ #
    def save_adapter(self, out_dir: str, extra: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(out_dir, exist_ok=True)
        save_file(cshlora_state_dict(self.base), os.path.join(out_dir, ADAPTER_FILE))
        sse = {k: v.detach().float().cpu() for k, v in self.sse_head.state_dict().items()}
        save_file(sse, os.path.join(out_dir, SSE_FILE))
        cfg = self.se_config.to_dict()
        cfg["num_adapted_layers"] = self.num_adapted_layers
        if extra:
            cfg.update(extra)
        with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
            json.dump(cfg, f, indent=2)

    def load_adapter(self, adapter_dir: str) -> None:
        load_cshlora_state_dict(self.base, _load_tensors(adapter_dir, ADAPTER_FILE, "cshlora_adapters.bin"))
        self.load_sse(adapter_dir)

    def load_sse(self, adapter_dir: str) -> None:
        """Warm-start only the SSE-U head (e.g. when the earlier adapter has
        already been merged into the backbone and must not be applied twice)."""
        sse = _load_tensors(adapter_dir, SSE_FILE, "sse_u.bin")
        self.sse_head.load_state_dict({k: v.float() for k, v in sse.items()})

    @classmethod
    def from_pretrained(
        cls,
        base_model: str,
        adapter_path: Optional[str] = None,
        config: Optional[ScaleEarthConfig] = None,
        attn_implementation: str = "auto",
        **load_kwargs,
    ) -> "ScaleEarthModel":
        """Load the Stage-1 backbone (bf16) and attach CS-HLoRA + SSE-U.

        With ``adapter_path`` the adapter config and weights are restored from
        a directory written by :meth:`save_adapter`; otherwise a fresh adapter
        is initialised from ``config``.
        """
        from transformers import Qwen3VLForConditionalGeneration

        if adapter_path is not None:
            config = load_adapter_config(adapter_path)
        load_kwargs.setdefault("dtype", torch.bfloat16)
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, attn_implementation=resolve_attn_implementation(attn_implementation), **load_kwargs
        )
        model = cls(base, config)
        if adapter_path is not None:
            model.load_adapter(adapter_path)
        return model


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def resolve_attn_implementation(name: str) -> str:
    """``auto`` -> flash-attention 2 when installed and CUDA is present, else SDPA."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except Exception:
            pass
    return "sdpa"


def load_adapter_config(adapter_dir: str) -> ScaleEarthConfig:
    path = os.path.join(adapter_dir, CONFIG_FILE)
    if os.path.exists(path):
        with open(path) as f:
            return ScaleEarthConfig.from_dict(json.load(f))
    legacy = os.path.join(adapter_dir, "config.json")
    if os.path.exists(legacy):  # adapters written by the pre-release code
        with open(legacy) as f:
            d = json.load(f)
        return ScaleEarthConfig(rank=int(d["cshlora_rank"]), lora_alpha=float(d["cshlora_alpha"]))
    raise FileNotFoundError(f"no {CONFIG_FILE} in {adapter_dir}")


def _load_tensors(adapter_dir: str, name: str, legacy_name: str) -> Dict[str, torch.Tensor]:
    path = os.path.join(adapter_dir, name)
    if os.path.exists(path):
        return load_file(path)
    legacy = os.path.join(adapter_dir, legacy_name)
    if os.path.exists(legacy):
        return torch.load(legacy, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"neither {name} nor {legacy_name} found in {adapter_dir}")


def _as_lo_hi(gsd, batch: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if gsd is None:
        lo = torch.full((batch,), -1.0)
        return lo, lo.clone()
    t = torch.as_tensor(gsd, dtype=torch.float32)
    if t.dim() == 0:
        t = t.expand(batch)
    if t.dim() == 2:
        if t.shape != (batch, 2):
            raise ValueError(f"gsd ranges must have shape [{batch}, 2], got {tuple(t.shape)}")
        return t[:, 0].clone(), t[:, 1].clone()
    if t.shape[0] != batch:
        raise ValueError(f"gsd must have {batch} entries, got {t.shape[0]}")
    return t.clone(), t.clone()


def _scale_info(ctx: _ScaleContext) -> Dict[str, Any]:
    s = ctx.s_eff.detach().float().cpu()
    info: Dict[str, Any] = {
        "gsd": (10.0 ** s).tolist(),
        "log10_gsd": s.tolist(),
        "source": [SOURCE_NAMES[i] for i in ctx.source.cpu().tolist()],
    }
    if ctx.mu is not None:
        info["sse_gsd"] = (10.0 ** ctx.mu.detach().float().cpu()).tolist()
        info["sse_sigma"] = torch.exp(0.5 * ctx.log_var.detach().float().cpu()).tolist()
    return info
