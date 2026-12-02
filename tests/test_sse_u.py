import math

import torch

from scaleearth.models.sse_u import LOG_VAR_MAX, LOG_VAR_MIN, ScaleEstimationHeadU, gaussian_nll, interval_nll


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


def _interval_ref(mu, sigma, lo, hi):
    phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return -math.log(phi((hi - mu) / sigma) - phi((lo - mu) / sigma))


def test_interval_nll_matches_closed_form():
    cases = [(0.0, 0.3, -0.5, -0.1), (-0.3, 0.1, -0.52, -0.10), (1.0, 0.5, -0.5, -0.1), (-2.0, 0.2, -0.5, -0.1)]
    for mu, sigma, lo, hi in cases:
        got = interval_nll(torch.tensor([mu]), torch.tensor([2 * math.log(sigma)]),
                           torch.tensor([lo]), torch.tensor([hi]), torch.tensor([True]))
        assert math.isclose(got.item(), _interval_ref(mu, sigma, lo, hi), rel_tol=1e-4, abs_tol=1e-5)


def test_interval_nll_is_stable_far_in_the_tails_and_pulls_mu_inside():
    for mu0 in (-8.0, 8.0):  # far outside [-0.5, -0.1], very confident
        mu = torch.tensor([mu0], requires_grad=True)
        log_var = torch.tensor([-6.0], requires_grad=True)
        loss = interval_nll(mu, log_var, torch.tensor([-0.5]), torch.tensor([-0.1]), torch.tensor([True]))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(mu.grad).all() and torch.isfinite(log_var.grad).all()
        assert (mu.grad.item() > 0) == (mu0 > 0)  # descent moves mu towards the interval
        assert log_var.grad.item() < 0  # and widens sigma
    # inside the interval with a small sigma: essentially no penalty
    inside = interval_nll(torch.tensor([-0.3]), torch.tensor([2 * math.log(0.02)]),
                          torch.tensor([-0.5]), torch.tensor([-0.1]), torch.tensor([True]))
    assert inside.item() < 1e-4


def test_interval_nll_empty_mask():
    mu = torch.zeros(2, requires_grad=True)
    loss = interval_nll(mu, torch.zeros(2), torch.zeros(2), torch.ones(2), torch.zeros(2, dtype=torch.bool))
    assert loss.item() == 0.0 and loss.requires_grad
