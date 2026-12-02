"""End-to-end checks of ScaleEarthModel on a randomly initialised tiny Qwen3-VL."""

import math

import pytest
import torch

from conftest import make_batch, make_tiny_qwen3vl
from scaleearth.models import ScaleEarthConfig, ScaleEarthModel
from scaleearth.models.cs_hlora import CSHLoRALinear
from scaleearth.models.sse_u import gaussian_nll

TWO = dict(grids=((1, 4, 6), (1, 8, 4)))


def _perturb(model, std=0.05, seed=0):
    """Make the adapters non-trivial (B is zero-initialised)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.cshlora_modules().values():
            m.lora_B.weight.copy_(torch.randn(m.lora_B.weight.shape, generator=g) * std)


def test_adapters_only_in_llm_and_backbone_frozen(tiny_model):
    n_layers = tiny_model.base.config.text_config.num_hidden_layers
    assert tiny_model.num_adapted_layers == 7 * n_layers
    assert not any(isinstance(m, CSHLoRALinear) for m in tiny_model.visual.modules())
    names = [n for n, p in tiny_model.named_parameters() if p.requires_grad]
    assert all("cshlora" in n or n.startswith("sse_head") for n in names)
    assert any(n.startswith("sse_head") for n in names)


def test_loss_matches_hf_reference_at_init(tiny_base):
    batch = make_batch(**TWO)
    ref = tiny_base(**{k: v for k, v in batch.items() if k != "image_counts"}).loss
    model = ScaleEarthModel(tiny_base, ScaleEarthConfig(rank=8)).train()
    out = model(**batch, gsd_lo=torch.tensor([10.0, 0.3]), gsd_hi=torch.tensor([10.0, 0.8]))
    assert torch.allclose(out.vlm_loss, ref, atol=1e-5)
    # only the first sample is exact -> it alone supervises SSE-U
    expect = gaussian_nll(out.sse_mu, out.sse_log_var, torch.tensor([1.0, 0.0]), torch.tensor([True, False]))
    assert torch.allclose(out.gsd_nll, expect, atol=1e-6)
    assert torch.allclose(out.loss, out.vlm_loss + model.lambda_gsd * out.gsd_nll, atol=1e-6)


def test_training_scale_routing(tiny_model):
    tiny_model.train()
    tiny_model.se_config.p_e2e = 0.0
    batch = make_batch(grids=((1, 4, 4),) * 3)
    lo = torch.tensor([10.0, 0.3, -1.0])
    hi = torch.tensor([10.0, 0.8, -1.0])
    seen = []
    for _ in range(20):
        out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)
        assert math.isclose(out.s_eff[0].item(), 1.0, abs_tol=1e-6)  # exact -> log10(g)
        assert math.log10(0.3) - 1e-6 <= out.s_eff[1].item() <= math.log10(0.8) + 1e-6  # range draw
        assert torch.allclose(out.s_eff[2], out.sse_mu[2].clamp(-2, 3))  # unknown -> SSE-U
        assert out.scale_source.tolist() == [0, 0, 1]
        seen.append(out.s_eff[1].item())
    assert max(seen) - min(seen) > 0.05  # the range is resampled every step

    tiny_model.se_config.p_e2e = 1.0
    out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)
    assert torch.allclose(out.s_eff[0], out.sse_mu[0].clamp(-2, 3)) and out.scale_source[0] == 1
    assert out.exact_mask.tolist() == [True, False, False]  # still supervised by the true GSD


def test_inference_resolver_three_branches(tiny_model):
    tiny_model.eval()
    batch = make_batch(grids=((1, 4, 4),) * 4)
    del batch["labels"]
    lo = torch.tensor([0.15, 0.1, -1.0, -1.0])
    hi = torch.tensor([0.15, 4.5, -1.0, -1.0])

    tiny_model.se_config.sigma_threshold = 1e9  # SSE-U always confident
    out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)
    assert math.isclose(out.s_eff[0].item(), math.log10(0.15), abs_tol=1e-6)
    assert math.isclose(out.s_eff[1].item(), 0.5 * (math.log10(0.1) + math.log10(4.5)), abs_tol=1e-6)
    assert torch.allclose(out.s_eff[2:], out.sse_mu[2:].clamp(-2, 3))
    assert out.scale_source.tolist() == [0, 0, 1, 1]

    tiny_model.se_config.sigma_threshold = 0.0  # never confident -> 1 m fallback
    out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)
    assert out.s_eff[2:].eq(0.0).all() and out.scale_source.tolist() == [0, 0, 2, 2]
    assert out.logits.shape[:2] == batch["input_ids"].shape


def test_scale_changes_the_output_once_adapters_are_trained(tiny_model):
    tiny_model.eval()
    _perturb(tiny_model)
    batch = make_batch(grids=((1, 4, 4),))
    del batch["labels"]
    fine = tiny_model(**batch, gsd_lo=torch.tensor([0.1]), gsd_hi=torch.tensor([0.1])).logits
    coarse = tiny_model(**batch, gsd_lo=torch.tensor([30.0]), gsd_hi=torch.tensor([30.0])).logits
    again = tiny_model(**batch, gsd_lo=torch.tensor([0.1]), gsd_hi=torch.tensor([0.1])).logits
    assert not torch.allclose(fine, coarse, atol=1e-4)
    assert torch.allclose(fine, again)


def _grads(model, batch, lo, hi):
    model.zero_grad()
    torch.manual_seed(0)  # same range draws / SSE routing
    model(**batch, gsd_lo=lo, gsd_hi=hi).loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def test_gradients_reach_lora_gate_and_sse(tiny_model):
    tiny_model.train()
    _perturb(tiny_model)
    grads = _grads(tiny_model, make_batch(**TWO), torch.tensor([10.0, 0.3]), torch.tensor([10.0, 0.8]))
    expected = {n for n, p in tiny_model.named_parameters() if p.requires_grad}
    assert set(grads) == expected  # every trainable parameter is in the graph (DDP-safe)
    for key in ("lora_A.weight", "lora_B.weight", ".tau", ".alpha_sharpness"):
        assert any(n.endswith(key) and g.abs().sum() > 0 for n, g in grads.items()), key
    assert grads["sse_head.mu_head.weight"].abs().sum() > 0


@pytest.mark.parametrize("through", [True, False])
def test_vlm_loss_reaches_sse_only_through_the_gate(tiny_model, through):
    tiny_model.train()
    _perturb(tiny_model)
    tiny_model.se_config.p_e2e = 1.0  # every exact sample is routed through SSE-U
    tiny_model.se_config.grad_through_gate = through
    tiny_model.lambda_gsd = 0.0  # isolate L_VLM
    grads = _grads(tiny_model, make_batch(**TWO), torch.tensor([10.0, 0.5]), torch.tensor([10.0, 0.5]))
    g = grads["sse_head.mu_head.weight"].abs().sum().item()
    assert (g > 0) if through else (g == 0)
    assert grads["sse_head.log_var_head.weight"].abs().sum().item() == 0


def test_gradient_checkpointing_gives_identical_gradients(tiny_model):
    tiny_model.train()
    _perturb(tiny_model)
    tiny_model.se_config.p_e2e = 1.0
    batch = make_batch(**TWO)
    lo, hi = torch.tensor([10.0, 0.5]), torch.tensor([10.0, 0.5])
    ref = _grads(tiny_model, batch, lo, hi)
    tiny_model.gradient_checkpointing_enable()
    assert tiny_model.base.model.language_model.gradient_checkpointing
    ckpt = _grads(tiny_model, batch, lo, hi)
    assert set(ref) == set(ckpt)
    for n in ref:
        assert torch.allclose(ref[n], ckpt[n], atol=1e-6, rtol=1e-4), n


def test_multi_image_and_text_only_batches(tiny_model):
    tiny_model.train()
    # sample 0 has two images, sample 1 has one
    batch = make_batch(grids=((1, 4, 4), (1, 4, 8), (1, 8, 4)), image_counts=[2, 1])
    out = tiny_model(**batch, gsd_lo=torch.tensor([0.5, -1.0]), gsd_hi=torch.tensor([0.5, -1.0]))
    assert out.sse_mu.shape == (2,) and torch.isfinite(out.loss)

    text = make_batch(grids=((1, 4, 4),))
    ids = text["input_ids"][:, -8:]
    out = tiny_model(input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), labels=ids.clone())
    assert out.sse_mu is None and out.scale_source.tolist() == [2] and out.s_eff.item() == 0.0
    out.loss.backward()
    assert tiny_model.sse_head.mu_head.weight.grad is not None  # stays in the graph


def test_save_load_roundtrip(tiny_model, tmp_path):
    _perturb(tiny_model)
    with torch.no_grad():
        for m in tiny_model.cshlora_modules().values():
            m.tau.add_(0.123)
        tiny_model.sse_head.mu_head.bias.fill_(0.7)
    tiny_model.save_adapter(str(tmp_path), extra={"base_model": "stage1"})
    assert {p.name for p in tmp_path.iterdir()} == {
        "cshlora_adapters.safetensors", "sse_u.safetensors", "scaleearth_config.json",
    }
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) < 1_000_000  # no backbone weights

    from scaleearth.models.scaleearth import load_adapter_config

    cfg = load_adapter_config(str(tmp_path))
    assert cfg.rank == 8 and cfg.tau_init == (0.0, 1.0, 4.0)
    other = ScaleEarthModel(make_tiny_qwen3vl(), cfg)
    other.load_adapter(str(tmp_path))

    tiny_model.eval(), other.eval()
    batch = make_batch(grids=((1, 4, 4),))
    del batch["labels"]
    a = tiny_model(**batch)
    b = other(**batch)
    assert torch.allclose(a.logits, b.logits, atol=1e-5)
    assert torch.allclose(a.sse_mu, b.sse_mu) and torch.allclose(a.s_eff, b.s_eff)


def test_legacy_bin_checkpoint_is_readable(tiny_model, tmp_path):
    """Adapters saved by the pre-release code: *.bin files + config.json."""
    import json

    from scaleearth.models.cs_hlora import cshlora_state_dict

    _perturb(tiny_model)
    torch.save(cshlora_state_dict(tiny_model.base), tmp_path / "cshlora_adapters.bin")
    torch.save(tiny_model.sse_head.state_dict(), tmp_path / "sse_u.bin")
    (tmp_path / "config.json").write_text(json.dumps({"cshlora_rank": 8, "cshlora_alpha": 32.0, "vit_hidden_dim": 32}))

    from scaleearth.models.scaleearth import load_adapter_config

    other = ScaleEarthModel(make_tiny_qwen3vl(), load_adapter_config(str(tmp_path)))
    other.load_adapter(str(tmp_path))
    a = next(iter(tiny_model.cshlora_modules().values())).lora_B.weight
    b = next(iter(other.cshlora_modules().values())).lora_B.weight
    assert torch.allclose(a, b)


@pytest.mark.parametrize("num_beams", [1, 2])
def test_generate_conditions_on_scale(tiny_model, num_beams):
    tiny_model.eval()
    _perturb(tiny_model)
    batch = make_batch(**TWO)
    del batch["labels"]
    counts = batch.pop("image_counts")
    # left-pad for generation
    batch["input_ids"] = batch["input_ids"][:1]
    batch["attention_mask"] = batch["attention_mask"][:1]
    batch["pixel_values"] = batch["pixel_values"][:24]
    batch["image_grid_thw"] = batch["image_grid_thw"][:1]
    kw = dict(max_new_tokens=4, do_sample=False, num_beams=num_beams, use_cache=True)

    out = tiny_model.generate(gsd=0.3, **batch, **kw)
    assert out.shape[0] == 1 and out.shape[1] > batch["input_ids"].shape[1]
    info = tiny_model.last_scale_info
    assert info["source"][0] == "metadata" and math.isclose(info["gsd"][0], 0.3, rel_tol=1e-4)
    assert tiny_model.gate_state.s is None  # nothing leaks into the next call

    tiny_model.se_config.sigma_threshold = 0.0
    tiny_model.generate(**batch, **kw)
    assert tiny_model.last_scale_info["source"][0] == "fallback"
    assert math.isclose(tiny_model.last_scale_info["gsd"][0], 1.0, rel_tol=1e-6)

    tiny_model.se_config.sigma_threshold = 1e9
    tiny_model.generate(**batch, **kw)
    info = tiny_model.last_scale_info
    assert info["source"][0] == "sse" and math.isclose(info["gsd"][0], info["sse_gsd"][0], rel_tol=1e-4)

    est = tiny_model.estimate_scale(batch["pixel_values"], batch["image_grid_thw"])
    assert math.isclose(est["sse_gsd"][0], info["sse_gsd"][0], rel_tol=1e-4)


def test_generate_refuses_training_mode(tiny_model):
    tiny_model.train()
    with pytest.raises(RuntimeError):
        tiny_model.generate(input_ids=torch.ones(1, 3, dtype=torch.long))


def test_range_samples_supervise_sse_only_when_enabled(tiny_model):
    tiny_model.train()
    tiny_model.se_config.p_e2e = 0.0
    batch = make_batch(**TWO)
    lo, hi = torch.tensor([0.3, 0.1]), torch.tensor([0.8, 4.5])  # two range samples, no exact one

    out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)  # paper loss
    assert out.range_nll is None and out.gsd_nll.item() == 0.0
    assert torch.allclose(out.loss, out.vlm_loss)

    tiny_model.range_nll_weight = 1.0
    tiny_model.zero_grad()
    out = tiny_model(**batch, gsd_lo=lo, gsd_hi=hi)
    assert out.range_mask.tolist() == [True, True] and out.range_nll.item() > 0
    assert torch.allclose(out.loss, out.vlm_loss + tiny_model.lambda_gsd * out.range_nll, atol=1e-6)
    out.loss.backward()
    assert tiny_model.sse_head.mu_head.weight.grad.abs().sum() > 0

    # mixed batch: mean over all supervised samples
    out = tiny_model(**batch, gsd_lo=torch.tensor([10.0, 0.3]), gsd_hi=torch.tensor([10.0, 0.8]))
    expect = 0.5 * (out.gsd_nll + out.range_nll)
    assert torch.allclose(out.loss, out.vlm_loss + tiny_model.lambda_gsd * expect, atol=1e-6)


def test_adaptive_checkpointing_toggles_by_length_and_keeps_gradients(tiny_model):
    tiny_model.train()
    _perturb(tiny_model)
    batch = make_batch(**TWO)
    lo, hi = torch.tensor([10.0, 0.5]), torch.tensor([10.0, 0.5])
    ref = _grads(tiny_model, batch, lo, hi)

    tiny_model.gradient_checkpointing_enable()
    layers = tiny_model.base.model.language_model.layers
    assert not any(getattr(b, "gradient_checkpointing", False) for b in tiny_model.visual.blocks)  # frozen ViT
    seq = batch["input_ids"].shape[1]

    tiny_model.checkpoint_min_tokens = seq + 1  # this batch is "short": no checkpointing
    short = _grads(tiny_model, batch, lo, hi)
    assert not layers[0].gradient_checkpointing
    tiny_model.checkpoint_min_tokens = seq  # now it counts as long
    long = _grads(tiny_model, batch, lo, hi)
    assert layers[0].gradient_checkpointing
    for n in ref:
        assert torch.allclose(ref[n], short[n], atol=1e-6, rtol=1e-4), n
        assert torch.allclose(ref[n], long[n], atol=1e-6, rtol=1e-4), n


def test_load_sse_only(tiny_model, tmp_path):
    _perturb(tiny_model)
    with torch.no_grad():
        tiny_model.sse_head.mu_head.bias.fill_(0.42)
    tiny_model.save_adapter(str(tmp_path))
    other = ScaleEarthModel(make_tiny_qwen3vl(), ScaleEarthConfig(rank=8))
    other.load_sse(str(tmp_path))
    assert other.sse_head.mu_head.bias.item() == pytest.approx(0.42)
    assert next(iter(other.cshlora_modules().values())).lora_B.weight.abs().sum() == 0  # adapter untouched
