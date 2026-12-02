import math

import torch

from scaleearth.models.sse_u import LOG_VAR_MAX, LOG_VAR_MIN, ScaleEstimationHeadU, gaussian_nll


def test_shapes_and_clamp():
    head = ScaleEstimationHeadU(32)
    mu, log_var = head(torch.randn(5, 32))
    assert mu.shape == log_var.shape == (5,)
    with torch.no_grad():
        head.log_var_head.bias.fill_(1e3)
    assert head(torch.randn(3, 32))[1].eq(LOG_VAR_MAX).all()
    with torch.no_grad():
        head.log_var_head.bias.fill_(-1e3)
    assert head(torch.randn(3, 32))[1].eq(LOG_VAR_MIN).all()
    assert head(torch.randn(2, 7, 32))[0].shape == (2,)  # token input is mean-pooled


def test_nll_matches_closed_form_and_masks():
    mu = torch.tensor([0.0, 1.0, 5.0])
    log_var = torch.tensor([0.0, math.log(4.0), 0.0])
    target = torch.tensor([1.0, 1.0, -5.0])
    mask = torch.tensor([True, True, False])
    expected = 0.5 * ((1.0 + 0.0) + (0.0 + math.log(4.0))) / 2
    assert math.isclose(gaussian_nll(mu, log_var, target, mask).item(), expected, rel_tol=1e-6)


def test_nll_empty_mask_is_zero_but_in_graph():
    head = ScaleEstimationHeadU(8)
    mu, log_var = head(torch.randn(2, 8))
    loss = gaussian_nll(mu, log_var, torch.zeros(2), torch.zeros(2, dtype=torch.bool))
    assert loss.item() == 0.0
    loss.backward()
    assert head.mu_head.weight.grad is not None and head.mu_head.weight.grad.abs().sum() == 0


def test_confidently_wrong_pushes_variance_up():
    mu = torch.tensor([0.0])
    log_var = torch.tensor([-2.0], requires_grad=True)
    gaussian_nll(mu, log_var, torch.tensor([2.0]), torch.tensor([True])).backward()
    assert log_var.grad.item() < 0  # gradient descent increases log_var
