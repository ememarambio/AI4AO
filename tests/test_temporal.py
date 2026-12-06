"""Tests for AI4AO.Temporal: Catmull-Rom interpolation, DifferentiableDelayLine,
and MeanRevertingDelay."""
import math

import pytest
import torch

from AI4AO import (
    DifferentiableDelayLine,
    MeanRevertingDelay,
    catmull_rom_interp,
    catmull_rom_weights,
)
from AI4AO.Utils import DelayLine


# ---------------------------------------------------------------------------
# Catmull-Rom kernel & interpolation (Task 1.2)
# ---------------------------------------------------------------------------

def test_catmull_rom_weights_partition_of_unity_and_knots(device):
    u = torch.linspace(0.0, 1.0, 21, device=device, dtype=torch.float64)
    w = catmull_rom_weights(u)
    assert w.shape == (21, 4)
    torch.testing.assert_close(w.sum(dim=-1), torch.ones_like(u), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        catmull_rom_weights(torch.tensor(0.0, device=device, dtype=torch.float64)),
        torch.tensor([0.0, 1.0, 0.0, 0.0], device=device, dtype=torch.float64),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        catmull_rom_weights(torch.tensor(1.0, device=device, dtype=torch.float64)),
        torch.tensor([0.0, 0.0, 1.0, 0.0], device=device, dtype=torch.float64),
        atol=0.0,
        rtol=0.0,
    )


def test_catmull_rom_interp_reproduces_knots_and_linear_ramp(device):
    knots = torch.tensor([0.0, 1.0, 2.0, 3.0], device=device, dtype=torch.float64)
    q = torch.tensor([0.0, 1.0, 1.5, 2.0, 3.0], device=device, dtype=torch.float64)
    out = catmull_rom_interp(knots, q, dim=0)
    torch.testing.assert_close(out, q, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# DifferentiableDelayLine (Task 1.2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tau", [0.0, 1.0, 3.0])
def test_delay_line_integer_lags_match_utils_delay_line(device, tau):
    """Integer lags 0.0, 1.0, 3.0 match discrete AI4AO.Utils.DelayLine within atol=1e-7."""
    ref = DelayLine(tau)
    diff = DifferentiableDelayLine(D_max=6)

    for _ in range(10):
        cmd = torch.randn(4, 8, device=device, dtype=torch.float64)
        ref.push(cmd)
        diff.push(cmd)

        y_ref = ref.read()
        y_diff_scalar = diff.read(tau)
        y_diff_0d = diff.read(torch.tensor(tau, device=device, dtype=torch.float64))
        y_diff_batch = diff.read(torch.full((4,), tau, device=device, dtype=torch.float64))

        assert torch.allclose(y_diff_scalar, y_ref, atol=1e-7, rtol=0.0)
        assert torch.allclose(y_diff_0d, y_ref, atol=1e-7, rtol=0.0)
        assert torch.allclose(y_diff_batch, y_ref, atol=1e-7, rtol=0.0)


def test_delay_line_per_step_unroll_and_validation(device):
    dl = DifferentiableDelayLine(D_max=6)
    with pytest.raises(RuntimeError):
        dl.read(0.0)

    seq = torch.randn(3, 7, 5, device=device, dtype=torch.float64)
    per_step_lags = torch.linspace(0.0, 3.5, 7, device=device, dtype=torch.float64)
    out_unroll = dl.unroll(seq, per_step_lags)
    assert out_unroll.shape == seq.shape

    dl2 = DifferentiableDelayLine(D_max=6)
    out_manual = torch.stack([dl2.step(seq[:, t], per_step_lags[t]) for t in range(7)], dim=1)
    torch.testing.assert_close(out_unroll, out_manual, atol=1e-12, rtol=0.0)

    with pytest.raises(ValueError):
        dl.read(-0.1)
    with pytest.raises(ValueError):
        dl.read(4.01)  # D_max - 2 = 4.0
    with pytest.raises(ValueError):
        DifferentiableDelayLine(D_max=1)


def test_delay_line_c1_derivative_continuous_across_integer_boundary(device):
    """First derivative wrt tau across tau = 2.0 (1.9999 vs 2.0001) on a smooth
    float64 sinusoid is finite, non-zero, and agrees within rtol=1e-2."""
    D_max = 6
    dl = DifferentiableDelayLine(D_max=D_max)

    # Push 10 samples of a smooth sinusoid so all 6 slots are populated smoothly
    t_vals = torch.arange(10, device=device, dtype=torch.float64)
    omega = 0.7
    for k in range(10):
        x_k = torch.sin(omega * t_vals[k]).reshape(1, 1)
        dl.push(x_k)

    tau_left = torch.tensor(1.9999, device=device, dtype=torch.float64, requires_grad=True)
    y_left = dl.read(tau_left)
    (grad_left,) = torch.autograd.grad(y_left.sum(), tau_left)

    tau_right = torch.tensor(2.0001, device=device, dtype=torch.float64, requires_grad=True)
    y_right = dl.read(tau_right)
    (grad_right,) = torch.autograd.grad(y_right.sum(), tau_right)

    assert torch.isfinite(grad_left) and torch.isfinite(grad_right)
    assert grad_left.abs().item() > 1e-3
    assert grad_right.abs().item() > 1e-3
    assert torch.isclose(grad_left, grad_right, rtol=1e-2, atol=0.0)


def test_delay_line_double_precision_gradcheck(device):
    """Double-precision gradcheck passes wrt buffered history (2, 6, 5) and
    fractional lag tau = [1.35, 2.70] frames."""
    dl = DifferentiableDelayLine(D_max=6)
    history = torch.randn(2, 6, 5, device=device, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor([1.35, 2.70], device=device, dtype=torch.float64, requires_grad=True)

    def fn(h, lag):
        return dl.read(lag, history=h)

    assert torch.autograd.gradcheck(fn, (history, tau), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Also check multi-step out-of-place unroll gradcheck wrt input sequence and per-step lags
    seq = torch.randn(2, 5, 3, device=device, dtype=torch.float64, requires_grad=True)
    lags = torch.tensor([[0.4, 1.2, 2.3, 1.8, 3.1], [0.9, 1.7, 2.6, 0.5, 2.2]],
                        device=device, dtype=torch.float64, requires_grad=True)

    def unroll_fn(s, l):
        line = DifferentiableDelayLine(D_max=6)
        return line.unroll(s, l)

    assert torch.autograd.gradcheck(unroll_fn, (seq, lags), eps=1e-6, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# MeanRevertingDelay & analytical AR(1) KL (Task 1.3)
# ---------------------------------------------------------------------------

def test_mean_reverting_stationary_moments_and_step_equivalence(device):
    """Stationary rollout moments over T=5000, B=64 (second half) match
    analytical AR(1) mean, variance, and lag-1 autocorrelation."""
    mu_z, alpha, sigma_z, tau_max = 0.2, 0.8, 0.3, 4.0
    mrd = MeanRevertingDelay(
        tau_max=tau_max, mu_z=mu_z, alpha=alpha, sigma_z=sigma_z,
        device=device, dtype=torch.float64,
    )

    torch.manual_seed(42)
    T, B = 5000, 64
    with torch.no_grad():
        tau, z = mrd.sample_trajectory(T, batch_size=B, return_z=True)

    assert tau.shape == (B, T)
    assert z.shape == (B, T)
    assert torch.all((tau > 0.0) & (tau < tau_max))

    z_tail = z[:, T // 2:]
    emp_mean = z_tail.mean().item()
    emp_var = z_tail.var(unbiased=True).item()
    z_centered = z_tail - z_tail.mean()
    emp_acf1 = (z_centered[:, :-1] * z_centered[:, 1:]).mean().item() / emp_var

    expected_var = sigma_z**2 / (1.0 - alpha**2)
    assert abs(emp_mean - mu_z) < 0.03
    assert abs(emp_var - expected_var) / expected_var < 0.08
    assert abs(emp_acf1 - alpha) < 0.04

    # Step-by-step stateful sampling matches sample_trajectory with identical eps
    eps_small = torch.randn(3, 12, device=device, dtype=torch.float64)
    tau_traj, z_traj = mrd.sample_trajectory(12, eps=eps_small, return_z=True)
    mrd.reset()
    taus_step, zs_step = [], []
    for t in range(12):
        tau_t, z_t = mrd.step(eps=eps_small[:, t], return_z=True)
        taus_step.append(tau_t)
        zs_step.append(z_t)
    torch.testing.assert_close(torch.stack(taus_step, dim=-1), tau_traj, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(torch.stack(zs_step, dim=-1), z_traj, atol=1e-12, rtol=0.0)


def test_mean_reverting_kl_divergence_vanishes_at_prior_and_matches_mvn(device):
    """Analytical AR(1) KL vanishes at exact prior marginal (and i.i.d. limit),
    strictly increases on perturbation, and matches dense MultivariateNormal KL."""
    mu_z, alpha, sigma_z = 0.0, 0.5, 0.4
    mrd = MeanRevertingDelay(
        tau_max=4.0, mu_z=mu_z, alpha=alpha, sigma_z=sigma_z,
        device=device, dtype=torch.float64,
    )

    # 1. Exact marginal prior match (T=1) vanishes within atol=1e-7
    s0 = sigma_z / math.sqrt(1.0 - alpha**2)
    m_exact = torch.tensor([mu_z], device=device, dtype=torch.float64)
    s_exact = torch.tensor([s0], device=device, dtype=torch.float64)
    kl_zero = mrd.kl_divergence(m_exact, s_exact)
    assert kl_zero.ndim == 0
    assert abs(kl_zero.item()) < 1e-7

    # Perturbing m or s makes KL strictly positive
    assert mrd.kl_divergence(m_exact + 0.1, s_exact).item() > 0.0
    assert mrd.kl_divergence(m_exact, s_exact * 1.15).item() > 0.0
    assert mrd.kl_divergence(m_exact, s_exact * 0.85).item() > 0.0

    # 2. Multi-step (T,) and batched (B, T) match exact dense MultivariateNormal KL
    T = 8
    idx = torch.arange(T, device=device, dtype=torch.float64)
    v0 = sigma_z**2 / (1.0 - alpha**2)
    cov_prior = v0 * (alpha ** torch.abs(idx[:, None] - idx[None, :]))
    p_dist = torch.distributions.MultivariateNormal(
        torch.full((T,), mu_z, device=device, dtype=torch.float64),
        covariance_matrix=cov_prior,
    )

    m_batch = torch.randn(3, T, device=device, dtype=torch.float64) * 0.5
    s_batch = torch.rand(3, T, device=device, dtype=torch.float64) * 0.4 + 0.1
    kl_batch = mrd.kl_divergence(m_batch, s_batch)
    assert kl_batch.shape == (3,)

    for b in range(3):
        q_dist = torch.distributions.MultivariateNormal(
            m_batch[b], covariance_matrix=torch.diag(s_batch[b].pow(2))
        )
        kl_ref = torch.distributions.kl_divergence(q_dist, p_dist)
        kl_1d = mrd.kl_divergence(m_batch[b], s_batch[b])
        assert kl_1d.ndim == 0
        assert torch.isclose(kl_1d, kl_ref, atol=1e-10, rtol=1e-10)
        assert torch.isclose(kl_batch[b], kl_ref, atol=1e-10, rtol=1e-10)
        assert kl_1d.item() > 0.0

    # 3. Independent limit (alpha -> 0): multi-step match vanishes within atol=1e-7
    mrd_iid = MeanRevertingDelay(
        tau_max=4.0, mu_z=0.1, alpha=1e-8, sigma_z=0.4,
        device=device, dtype=torch.float64,
    )
    m_iid = torch.full((T,), 0.1, device=device, dtype=torch.float64)
    s_iid = torch.full((T,), 0.4, device=device, dtype=torch.float64)
    assert abs(mrd_iid.kl_divergence(m_iid, s_iid).item()) < 1e-7
    assert mrd_iid.kl_divergence(m_iid + 0.05, s_iid).item() > 0.0
    assert mrd_iid.kl_divergence(m_iid, s_iid * 1.1).item() > 0.0


def test_mean_reverting_double_precision_gradcheck(device):
    """Double-precision gradcheck on sample_trajectory and kl_divergence wrt
    (mu_z, raw_alpha, raw_sigma)."""
    mrd = MeanRevertingDelay(
        tau_max=4.0, mu_z=0.15, alpha=0.72, sigma_z=0.35,
        device=device, dtype=torch.float64,
    )
    eps = torch.randn(2, 8, device=device, dtype=torch.float64)

    mu0 = mrd.mu_z.detach().clone().requires_grad_(True)
    ra0 = mrd.raw_alpha.detach().clone().requires_grad_(True)
    rs0 = mrd.raw_sigma.detach().clone().requires_grad_(True)

    def traj_fn(mu, ra, rs):
        mrd._parameters["mu_z"] = mu
        mrd._parameters["raw_alpha"] = ra
        mrd._parameters["raw_sigma"] = rs
        return mrd.sample_trajectory(8, eps=eps)

    assert torch.autograd.gradcheck(traj_fn, (mu0, ra0, rs0), eps=1e-6, atol=1e-5, rtol=1e-4)

    m = torch.randn(2, 6, device=device, dtype=torch.float64, requires_grad=True)
    s = (torch.rand(2, 6, device=device, dtype=torch.float64) * 0.4 + 0.2).requires_grad_(True)

    def kl_fn(m_in, s_in, mu, ra, rs):
        mrd._parameters["mu_z"] = mu
        mrd._parameters["raw_alpha"] = ra
        mrd._parameters["raw_sigma"] = rs
        return mrd.kl_divergence(m_in, s_in)

    assert torch.autograd.gradcheck(kl_fn, (m, s, mu0, ra0, rs0), eps=1e-6, atol=1e-5, rtol=1e-4)
