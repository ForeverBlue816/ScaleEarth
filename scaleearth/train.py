"""Stage 2: joint CS-HLoRA + SSE-U training on a frozen Stage-1 backbone.

    L = L_VLM(s_eff) + lambda_gsd(t) * L_nll

Single GPU:
    python -m scaleearth.train --config configs/stage2_geoscale.yaml

Multi-GPU (DDP):
    torchrun --nproc_per_node 4 -m scaleearth.train --config configs/stage2_geoscale.yaml

Any config key can be overridden on the command line (``--learning_rate 5e-5``).
The run resumes automatically from the newest ``checkpoint-*`` in ``output_dir``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import transformers
import yaml
from transformers import AutoProcessor, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from scaleearth.data import BalancedScaleSampler, GSDVQACollator, GSDVQADataset
from scaleearth.models import ScaleEarthConfig, ScaleEarthModel, group_slices

logger = logging.getLogger("scaleearth.train")


@dataclass
class ScaleEarthTrainingArguments(TrainingArguments):
    # --- model ---
    base_model: str = field(default="", metadata={"help": "Stage-1 checkpoint (local dir or hub id)."})
    init_adapter: Optional[str] = field(
        default=None, metadata={"help": "Optional adapter directory to initialise CS-HLoRA + SSE-U from."}
    )
    init_sse: Optional[str] = field(
        default=None, metadata={"help": "Optional adapter directory to initialise only the SSE-U head from."}
    )
    attn_implementation: str = field(default="auto", metadata={"help": "auto | flash_attention_2 | sdpa | eager"})

    # --- CS-HLoRA ---
    cshlora_rank: int = 64
    cshlora_alpha: float = 32.0
    cshlora_dropout: float = 0.0
    gate_alpha_init: float = 5.0
    tau_init: str = field(default="0,1,4", metadata={"help": "log10(GSD) anchors of the rank groups."})
    tau_group_sizes: str = field(default="11,21,32", metadata={"help": "Rank-group sizes at rank 64."})
    tau_anchor_decay: Optional[float] = field(
        default=None, metadata={"help": "Decay of tau towards its init (defaults to weight_decay)."}
    )
    gate_lr: Optional[float] = field(
        default=None, metadata={"help": "Learning rate of tau / alpha (defaults to learning_rate)."}
    )

    # --- SSE-U / scale routing ---
    sse_lr: float = 1e-4
    p_e2e: float = field(default=0.2, metadata={"help": "Prob. of replacing an exact GSD by the SSE-U estimate."})
    grad_through_gate: bool = field(
        default=True, metadata={"help": "Back-propagate L_VLM into SSE-U through the gate."}
    )
    lambda_gsd: float = 0.1
    lambda_gsd_warmup: float = field(default=0.3, metadata={"help": "lambda_gsd during the warm-up fraction."})
    lambda_gsd_warmup_fraction: float = 0.1
    sigma_threshold: float = 0.3
    fallback_gsd: float = 1.0
    range_nll_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the interval likelihood that lets range-annotated samples supervise "
                          "SSE-U. 0 = paper loss (exact-GSD samples only)."},
    )

    # --- efficiency (no effect on the optimisation target) ---
    checkpoint_min_tokens: int = field(
        default=0,
        metadata={"help": "With gradient_checkpointing, only checkpoint sequences of at least this many "
                          "tokens; shorter ones skip the recomputation. 0 = always checkpoint."},
    )
    cost_aware_order: bool = field(
        default=True,
        metadata={"help": "Give all DDP ranks similarly sized samples at each micro-step."},
    )

    # --- data ---
    dataset_config: str = field(default="", metadata={"help": "JSON list of dataset entries."})
    min_pixels: int = 3136
    max_pixels: int = 12_845_056
    model_max_length: int = 16_384
    max_train_samples: Optional[int] = None

    # --- BalancedScaleSampler ---
    exact_ratio: float = 0.25
    min_scale_bins: int = 2


# ---------------------------------------------------------------------- #
# Callbacks
# ---------------------------------------------------------------------- #
class ScaleScheduleCallback(TrainerCallback):
    """lambda_gsd schedule (0.3 for the first 10% of steps, then 0.1) and the
    init-anchored decay of the gate thresholds."""

    def __init__(self, model: ScaleEarthModel, args: ScaleEarthTrainingArguments):
        self.model = model
        self.args = args
        decay = args.tau_anchor_decay
        self.tau_decay = args.weight_decay if decay is None else decay
        self.taus = [m for m in model.cshlora_modules().values()]

    def _lambda(self, step: int, max_steps: int) -> float:
        if max_steps > 0 and step < self.args.lambda_gsd_warmup_fraction * max_steps:
            return self.args.lambda_gsd_warmup
        return self.args.lambda_gsd

    def on_step_begin(self, args, state, control, **kwargs):
        self.model.lambda_gsd = self._lambda(state.global_step, state.max_steps)

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        if self.tau_decay <= 0 or optimizer is None:
            return
        lr = next((g["lr"] for g in optimizer.param_groups if g.get("group_name") == "gate"), None)
        if lr is None:
            return
        with torch.no_grad():
            for m in self.taus:
                # decoupled weight decay, anchored at the physical initialisation
                m.tau.add_(m.tau_anchor.to(m.tau.device) - m.tau, alpha=lr * self.tau_decay)


# ---------------------------------------------------------------------- #
# Trainer
# ---------------------------------------------------------------------- #
class ScaleEarthTrainer(Trainer):
    def __init__(self, *args, train_sampler=None, source_names=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_sampler = train_sampler
        self._source_names = list(source_names or [])
        self._stats: Dict[str, List[float]] = defaultdict(list)

    # -- data ---------------------------------------------------------- #
    def _get_train_sampler(self, *args, **kwargs):
        return self._train_sampler if self._train_sampler is not None else super()._get_train_sampler(*args, **kwargs)

    # -- optimisation -------------------------------------------------- #
    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        model: ScaleEarthModel = self.model
        lora, gate = [], []
        for name, p in model.base.named_parameters():
            if not p.requires_grad:
                continue
            (gate if name.endswith((".tau", ".alpha_sharpness")) else lora).append(p)
        sse = [p for p in model.sse_head.parameters() if p.requires_grad]
        groups = [
            {"params": lora, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay, "group_name": "lora"},
            # tau / alpha: no decay towards zero (tau is decayed towards its init instead)
            {"params": gate, "lr": self.args.gate_lr or self.args.learning_rate, "weight_decay": 0.0, "group_name": "gate"},
            {"params": sse, "lr": self.args.sse_lr, "weight_decay": 0.0, "group_name": "sse"},
        ]
        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, model)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        self._record(outputs, inputs)
        return (outputs.loss, outputs) if return_outputs else outputs.loss

    # -- logging ------------------------------------------------------- #
    @torch.no_grad()
    def _record(self, out, inputs) -> None:
        st = self._stats
        st["vlm_loss"].append(float(out.vlm_loss))
        if out.sse_mu is not None:
            exact = out.exact_mask
            if bool(exact.any()):
                st["gsd_nll"].append(float(out.gsd_nll))
                target = torch.log10(inputs["gsd_lo"].clamp_min(1e-6)).to(out.sse_mu.device)
                st["sse_abs_err_log10"].append(float((out.sse_mu - target)[exact].abs().mean()))
            if out.range_nll is not None and bool(out.range_mask.any()):
                st["range_nll"].append(float(out.range_nll))
            st["sse_sigma"].append(float(torch.exp(0.5 * out.sse_log_var).mean()))
        st["s_eff"].append(float(out.s_eff.mean()))
        st["frac_exact"].append(float(out.exact_mask.float().mean()))
        st["frac_sse_routed"].append(float((out.scale_source == 1).float().mean()))

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        if "loss" in logs and self._stats:
            for k, v in self._stats.items():
                if v:
                    logs[k] = round(sum(v) / len(v), 5)
            self._stats = defaultdict(list)
            logs["lambda_gsd"] = self.model.lambda_gsd
            logs.update(_gate_stats(self.model))
            if torch.cuda.is_available():
                logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        super().log(logs, *args, **kwargs)

    # -- checkpoints: adapter + SSE-U only, never the 17 GB backbone ----- #
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_adapter(output_dir, extra={"base_model": self.args.base_model})
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        (model or self.model).load_adapter(resume_from_checkpoint)
        logger.info("restored adapter + SSE-U from %s", resume_from_checkpoint)


@torch.no_grad()
def _gate_stats(model: ScaleEarthModel) -> Dict[str, float]:
    mods = list(model.cshlora_modules().values())
    tau = torch.stack([m.tau.detach().float().cpu() for m in mods])  # [layers, rank]
    alpha = torch.stack([m.alpha_sharpness.detach().float().cpu() for m in mods])
    stats = {"alpha_mean": round(float(alpha.mean()), 4)}
    names = ("object", "structure", "semantic")
    slices = group_slices(tau.shape[1], model.se_config.tau_group_sizes)
    for i, sl in enumerate(slices):
        name = names[i] if len(slices) == len(names) else f"group{i}"
        stats[f"tau_{name}"] = round(float(tau[:, sl].mean()), 4)
    return stats


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> ScaleEarthTrainingArguments:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None, help="YAML file with training arguments.")
    known, overrides = pre.parse_known_args(argv)

    arg_list: List[str] = []
    if known.config:
        with open(known.config) as f:
            cfg = yaml.safe_load(f) or {}
        for key, value in cfg.items():
            if value is None:
                continue
            arg_list += [f"--{key}", str(value)]
    arg_list += overrides  # the command line wins over the YAML

    parser = transformers.HfArgumentParser(ScaleEarthTrainingArguments)
    (args,) = parser.parse_args_into_dataclasses(args=arg_list)
    if not args.base_model:
        raise ValueError("base_model is required: the Stage-1 checkpoint directory or hub id")
    if not args.dataset_config:
        raise ValueError("dataset_config is required")
    return args


def _floats(text: str) -> tuple:
    return tuple(float(x) for x in str(text).split(","))


def build_model(args: ScaleEarthTrainingArguments) -> ScaleEarthModel:
    config = ScaleEarthConfig(
        rank=args.cshlora_rank,
        lora_alpha=args.cshlora_alpha,
        lora_dropout=args.cshlora_dropout,
        alpha_init=args.gate_alpha_init,
        tau_init=_floats(args.tau_init),
        tau_group_sizes=tuple(int(x) for x in _floats(args.tau_group_sizes)),
        p_e2e=args.p_e2e,
        grad_through_gate=args.grad_through_gate,
        sigma_threshold=args.sigma_threshold,
        fallback_gsd=args.fallback_gsd,
    )
    model = ScaleEarthModel.from_pretrained(
        args.base_model,
        config=config,
        attn_implementation=args.attn_implementation,
    )
    model.base.config.use_cache = False
    model.range_nll_weight = args.range_nll_weight
    model.checkpoint_min_tokens = args.checkpoint_min_tokens
    if args.init_adapter:
        model.load_adapter(args.init_adapter)
    if args.init_sse:
        model.load_sse(args.init_sse)
    return model


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    is_main = args.process_index == 0
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO if is_main else logging.WARNING,
        stream=sys.stdout,
    )
    os.makedirs(args.output_dir, exist_ok=True)

    model = build_model(args)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(
        "CS-HLoRA on %d projections | trainable %.1fM / %.1fM params (%.2f%%)",
        model.num_adapted_layers, n_train / 1e6, n_total / 1e6, 100 * n_train / n_total,
    )

    processor = AutoProcessor.from_pretrained(args.base_model)
    with open(args.dataset_config) as f:
        dataset_configs = json.load(f)
    dataset = GSDVQADataset(
        processor,
        dataset_configs,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        model_max_length=args.model_max_length,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    logger.info("train set: %s", dataset.summary())

    # One sampler window = the samples behind one optimizer step.
    group = args.per_device_train_batch_size * max(1, args.world_size)  # samples per micro-step
    window = group * args.gradient_accumulation_steps
    sampler = BalancedScaleSampler(
        dataset.gsd_lo,
        dataset.gsd_hi,
        window_size=window,
        exact_ratio=args.exact_ratio,
        min_scale_bins=args.min_scale_bins,
        seed=args.seed,
        costs=dataset.costs if args.cost_aware_order else None,
        group_size=group,
    )
    logger.info(
        "sampler: window=%d (>= %d exact, >= %d scale tiers), %d optimizer steps per epoch, "
        "every sample drawn at least once (%d re-draws)",
        sampler.window_size, sampler.exact_per_window, sampler.min_scale_bins, sampler.num_windows,
        len(sampler) - len(dataset),
    )

    trainer = ScaleEarthTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=GSDVQACollator(pad_token_id=processor.tokenizer.pad_token_id),
        train_sampler=sampler,
        source_names=dataset.source_names,
        callbacks=[ScaleScheduleCallback(model, args)],
    )

    last = get_last_checkpoint(args.output_dir)
    if last:
        logger.info("resuming from %s", last)
    trainer.train(resume_from_checkpoint=last)

    final_dir = os.path.join(args.output_dir, "adapter_final")
    trainer.save_model(final_dir)
    trainer.save_state()
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)
        logger.info("done. adapter + SSE-U saved to %s", final_dir)


if __name__ == "__main__":
    main()
