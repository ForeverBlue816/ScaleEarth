import torch
import torch.nn as nn

from scaleearth.models.cs_hlora import (
    CSHLoRA,
    CSHLoRALinear,
    GateState,
    build_tau_init,
    cshlora_state_dict,
    group_slices,
    inject_cshlora,
    load_cshlora_state_dict,
)


def test_tau_init_default_groups():
    tau = build_tau_init(64)
    assert tau[:11].eq(0.0).all() and tau[11:32].eq(1.0).all() and tau[32:].eq(4.0).all()
    assert [(s.start, s.stop) for s in group_slices(64)] == [(0, 11), (11, 32), (32, 64)]


def test_tau_init_rescales_with_rank():
    tau = build_tau_init(16)
    assert tau.shape == (16,)
    assert sorted(set(tau.tolist())) == [0.0, 1.0, 4.0]
    assert (tau[1:] >= tau[:-1]).all()


def test_gate_follows_paper_figure():
    m = CSHLoRA(8, 8, rank=64)
    fine = m.gate(torch.log10(torch.tensor([0.1])))[0]
    coarse = m.gate(torch.log10(torch.tensor([20.0])))[0]
    # 0.1 m: object, structure and semantic ranks all active
    assert (fine > 0.99).all()
    # 20 m: object and structure ranks are off, semantic ranks stay on
    assert (coarse[:11] < 0.01).all() and (coarse[11:32] < 0.2).all() and (coarse[32:] > 0.99).all()
    # exactly at the object anchor (1 m) the object gate is half open
    assert torch.allclose(m.gate(torch.tensor([0.0]))[0, :11], torch.full((11,), 0.5))


def test_gate_is_monotone_in_scale():
    m = CSHLoRA(8, 8, rank=64)
    s = torch.linspace(-2, 3, 50)
    g = m.gate(s)
    assert (g[1:] <= g[:-1] + 1e-6).all()


def test_zero_init_keeps_base_output():
    base = nn.Linear(16, 12)
    state = GateState()
    layer = CSHLoRALinear(base, state, rank=8)
    x = torch.randn(2, 5, 16)
    state.s = torch.tensor([0.0, 1.0])
    assert torch.allclose(layer(x), base(x))


def test_gate_is_per_sample_and_none_means_plain_lora():
    torch.manual_seed(0)
    base = nn.Linear(16, 12)
    state = GateState()
    layer = CSHLoRALinear(base, state, rank=64)
    nn.init.normal_(layer.cshlora.lora_B.weight, std=0.1)
    x = torch.randn(1, 5, 16).repeat(2, 1, 1)

    state.s = torch.tensor([-1.0, 1.5])
    out = layer(x)
    assert not torch.allclose(out[0], out[1])  # same input, different scale

    state.s = None
    a = layer.cshlora
    plain = base(x) + (x @ a.lora_A.weight.T @ a.lora_B.weight.T) * a.scaling
    assert torch.allclose(layer(x), plain, atol=1e-5)

    # a very fine scale opens every gate -> equals the plain LoRA
    state.s = torch.tensor([-6.0, -6.0])
    assert torch.allclose(layer(x), plain, atol=1e-4)


def test_expanded_batch_for_beam_search():
    base = nn.Linear(16, 12)
    state = GateState()
    layer = CSHLoRALinear(base, state, rank=8)
    nn.init.normal_(layer.cshlora.lora_B.weight, std=0.1)
    state.s = torch.tensor([-1.0, 1.5])
    x = torch.randn(2, 5, 16)
    ref = layer(x)
    out = layer(x.repeat_interleave(3, dim=0))
    assert torch.allclose(out, ref.repeat_interleave(3, dim=0), atol=1e-6)


def test_bf16_backbone_with_float32_adapter():
    base = nn.Linear(16, 12).to(torch.bfloat16)
    state = GateState()
    layer = CSHLoRALinear(base, state, rank=8)
    nn.init.normal_(layer.cshlora.lora_B.weight, std=0.1)
    state.s = torch.tensor([0.3])
    out = layer(torch.randn(1, 4, 16, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    a = layer.cshlora
    assert a.lora_A.weight.dtype == torch.float32 and a.tau.dtype == torch.float32
    assert a.tau.grad is not None and a.alpha_sharpness.grad is not None
    assert base.weight.grad is None


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.ModuleDict({"q_proj": nn.Linear(8, 8)})
        self.language_model = nn.ModuleDict(
            {"layer0": nn.ModuleDict({n: nn.Linear(8, 8) for n in ("q_proj", "v_proj", "up_proj", "norm")})}
        )


def test_inject_only_touches_llm_targets_and_roundtrips():
    toy = _Toy()
    state = GateState()
    n = inject_cshlora(toy, state, rank=4)
    assert n == 3
    assert isinstance(toy.visual["q_proj"], nn.Linear)
    assert isinstance(toy.language_model["layer0"]["norm"], nn.Linear)
    assert isinstance(toy.language_model["layer0"]["q_proj"], CSHLoRALinear)

    sd = cshlora_state_dict(toy)
    assert "language_model.layer0.q_proj.cshlora.lora_A.weight" in sd
    assert "language_model.layer0.q_proj.cshlora.tau" in sd
    assert "language_model.layer0.q_proj.cshlora.alpha_sharpness" in sd
    assert not any("tau_anchor" in k or "original_linear" in k for k in sd)

    other = _Toy()
    inject_cshlora(other, GateState(), rank=4)
    for k in sd:
        sd[k] = sd[k] + 1.0
    load_cshlora_state_dict(other, sd)
    assert torch.allclose(other.language_model["layer0"]["q_proj"].cshlora.tau, sd["language_model.layer0.q_proj.cshlora.tau"])
