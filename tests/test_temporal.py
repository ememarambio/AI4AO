"""Tests for AI4AO.Temporal: Catmull-Rom interpolation, DifferentiableDelayLine,
and MeanRevertingDelay."""
import math

import pytest
import torch

from AI4AO import (
    DMEpochSchedule,
    DMSettlingFilter,
    DeformableMirror,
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


# ---------------------------------------------------------------------------
# DMSettlingFilter (Task 2.1)
# ---------------------------------------------------------------------------

def test_settling_unit_step_follows_analytical_exponential(device):
    """From a_{-1} = 0 with constant u_t = 1.0 and beta = 0.4, a_t matches
    1.0 - (1.0 - 0.4)**(t + 1) within atol=1e-6 for t = 0..6."""
    total_act = 13
    beta = 0.4
    filt = DMSettlingFilter(total_act=total_act, beta=beta, device=device, dtype=torch.float64)
    u = torch.ones(1, total_act, device=device, dtype=torch.float64)

    for t in range(7):
        a_t = filt.step(u)
        expected = torch.full((1, total_act), 1.0 - (1.0 - beta) ** (t + 1), device=device, dtype=torch.float64)
        assert torch.allclose(a_t, expected, atol=1e-6, rtol=0.0)

    # unroll matches step-by-step identically
    filt.reset()
    u_seq = torch.ones(1, 7, total_act, device=device, dtype=torch.float64)
    a_seq = filt.unroll(u_seq)
    for t in range(7):
        expected = 1.0 - (1.0 - beta) ** (t + 1)
        assert torch.allclose(
            a_seq[:, t],
            torch.full((1, total_act), expected, device=device, dtype=torch.float64),
            atol=1e-6,
            rtol=0.0,
        )


def test_settling_instantaneous_limit_matches_static_dm(tiny_wfs_params, tiny_dm_params, device):
    """At beta = 1.0, DMSettlingFilter paired with a float64 DM reproduces
    static dm(u_t) in meters within atol=1e-7."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device).double().eval()
    total_act = int(dm.totalAct.item())
    filt = DMSettlingFilter(total_act=total_act, beta=1.0, device=device, dtype=torch.float64)
    assert filt.instantaneous is True

    u_seq = torch.randn(2, 4, total_act, device=device, dtype=torch.float64)
    for t in range(4):
        opd_settled = filt.surface_step(u_seq[:, t], dm=dm)
        opd_static = dm(u_seq[:, t])
        assert opd_settled.dtype == torch.float64
        assert torch.allclose(opd_settled, opd_static, atol=1e-7, rtol=0.0)

    filt.reset()
    opd_unrolled = filt.unroll(u_seq, dm=dm)
    for t in range(4):
        assert torch.allclose(opd_unrolled[:, t], dm(u_seq[:, t]), atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("per_actuator", [False, True])
def test_settling_masked_pupil_finite_gradients_and_gradcheck(
    tiny_wfs_params, tiny_dm_params, device, per_actuator
):
    """Masked-pupil finite gradients and float64 gradcheck at beta=0.65 over a
    4-step sequence (2, 4, totalAct) wrt commands and _logit_beta."""
    from AI4AO.Utils import MakePupil

    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device).double().eval()
    annular = MakePupil(dm.Nres, device, central_obstruction=0.3)
    annular[:, dm.Nres // 2:] = False
    dm.pupil = annular
    dm.MakeZonalModes()

    total_act = int(dm.totalAct.item())
    init_beta = (
        torch.linspace(0.45, 0.85, total_act, device=device, dtype=torch.float64)
        if per_actuator
        else 0.65
    )
    filt = DMSettlingFilter(
        total_act=total_act,
        beta=init_beta,
        per_actuator=per_actuator,
        device=device,
        dtype=torch.float64,
    )

    u_seq = torch.randn(2, 4, total_act, device=device, dtype=torch.float64, requires_grad=True)
    opd_seq = filt.unroll(u_seq, dm=dm)
    weights = torch.randn_like(opd_seq)
    ((opd_seq * weights).sum() * 1e5).backward()

    assert u_seq.grad is not None and torch.isfinite(u_seq.grad).all()
    assert filt._logit_beta.grad is not None and torch.isfinite(filt._logit_beta.grad).all()
    assert filt._logit_beta.grad.abs().sum().item() > 0.0

    # Double-precision gradcheck wrt both commands and _logit_beta
    u0 = torch.randn(2, 4, total_act, device=device, dtype=torch.float64, requires_grad=True)
    lb0 = filt._logit_beta.detach().clone().requires_grad_(True)

    def fn(u_in, lb_in):
        f = DMSettlingFilter(
            total_act=total_act,
            beta=0.65,
            per_actuator=per_actuator,
            device=device,
            dtype=torch.float64,
        )
        f._parameters["_logit_beta"] = lb_in
        return (f.unroll(u_in, dm=dm) * weights).sum() * 1e5

    assert torch.autograd.gradcheck(fn, (u0, lb0), eps=1e-6, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# DMEpochSchedule (Task 2.2)
# ---------------------------------------------------------------------------

def test_epoch_schedule_single_if_build_and_isolated_epoch_gradients(
    tiny_wfs_params, tiny_dm_params, device, monkeypatch
):
    """K=3 epochs over T=30 frames (10 frames/epoch): propagating a 10-frame
    single-epoch batch calls MakeZonalModes once, returns (totalAct, Nres, Nres)
    IFs, and routes non-zero gradients exclusively to epoch k."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device).double().train()
    orig_rot = dm._rotationAngle.detach().clone()
    orig_mech = dm._mechCoupling.detach().clone()
    orig_if = dm.IF.detach().clone()

    sched = DMEpochSchedule(
        dm,
        num_epochs=3,
        active_params=("rotationAngle", "mechCoupling"),
        epoch_times=[5.0, 15.0, 25.0],
    )
    sched.set_epoch_values("rotationAngle", [0.0, 2.0, 4.0])
    sched.set_epoch_values("mechCoupling", [0.30, 0.36, 0.42])

    call_count = 0
    orig_make_zonal = dm.MakeZonalModes

    def counting_make_zonal():
        nonlocal call_count
        call_count += 1
        return orig_make_zonal()

    monkeypatch.setattr(dm, "MakeZonalModes", counting_make_zonal)

    total_act = int(dm.totalAct.item())
    a_epoch = torch.randn(10, total_act, device=device, dtype=torch.float64, requires_grad=True)

    IF_1 = sched.build_epoch_if(1)
    assert call_count == 1
    assert IF_1.shape == (total_act, dm.Nres, dm.Nres)
    assert IF_1.dtype == torch.float64

    # Reset count and test forward_epoch directly on 10-frame single-epoch batch
    call_count = 0
    opd_batch = sched.forward_epoch(1, a_epoch)
    assert call_count == 1
    assert opd_batch.shape == (10, dm.Nres, dm.Nres)

    weights = torch.randn_like(opd_batch)
    ((opd_batch * weights).sum() * 1e5).backward()

    # Underlying DM parameters and IF are untouched
    assert torch.equal(dm._rotationAngle.detach(), orig_rot)
    assert torch.equal(dm._mechCoupling.detach(), orig_mech)
    assert torch.equal(dm.IF.detach(), orig_if)
    assert dm._rotationAngle.grad is None
    assert dm._mechCoupling.grad is None

    # Gradients land ONLY in epoch 1 (zeros at epochs 0 and 2)
    assert a_epoch.grad is not None and torch.isfinite(a_epoch.grad).all()
    for name in ("rotationAngle", "mechCoupling"):
        g = sched.epoch_params[name].grad
        assert g is not None and torch.isfinite(g).all()
        assert g[1].abs().sum().item() > 0.0
        assert torch.equal(g[0], torch.zeros_like(g[0]))
        assert torch.equal(g[2], torch.zeros_like(g[2]))


def test_epoch_schedule_at_time_knots_midpoint_and_physical_units(
    tiny_wfs_params, tiny_dm_params, device
):
    """Post-fit Catmull-Rom .at_time(t) matches epoch knots within atol=1e-6
    and midpoint t=20.0 s equals 1.5 deg within atol=1e-5."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device).double().eval()
    times = [5.0, 15.0, 25.0, 35.0]
    sched = DMEpochSchedule(
        dm,
        num_epochs=4,
        active_params=("rotationAngle", "shiftX", "shiftY", "radialScaling", "mechCoupling", "beta"),
        epoch_times=times,
    )
    rot_knots = [0.0, 1.0, 2.0, 3.0]
    shift_knots = [0.0, 0.01, 0.02, 0.03]
    scale_knots = [-2.0, 0.0, 2.0, 4.0]
    mech_knots = [0.25, 0.30, 0.35, 0.40]
    beta_knots = [0.5, 0.6, 0.7, 0.8]

    sched.set_epoch_values("rotationAngle", rot_knots)
    sched.set_epoch_values("shiftX", shift_knots)
    sched.set_epoch_values("radialScaling", scale_knots)
    sched.set_epoch_values("mechCoupling", mech_knots)
    sched.set_epoch_values("beta", beta_knots)

    at_knots = sched.at_time(torch.tensor(times, device=device, dtype=torch.float64))
    assert torch.allclose(
        at_knots["rotationAngle"],
        torch.tensor(rot_knots, device=device, dtype=torch.float64),
        atol=1e-6,
        rtol=0.0,
    )
    assert torch.allclose(
        at_knots["shiftX"],
        torch.tensor(shift_knots, device=device, dtype=torch.float64),
        atol=1e-6,
        rtol=0.0,
    )
    assert torch.allclose(
        at_knots["radialScaling"],
        torch.tensor(scale_knots, device=device, dtype=torch.float64),
        atol=1e-6,
        rtol=0.0,
    )
    assert torch.allclose(
        at_knots["mechCoupling"],
        torch.tensor(mech_knots, device=device, dtype=torch.float64),
        atol=1e-6,
        rtol=0.0,
    )
    assert torch.allclose(
        at_knots["beta"],
        torch.tensor(beta_knots, device=device, dtype=torch.float64),
        atol=1e-6,
        rtol=0.0,
    )

    at_mid = sched.at_time(20.0)
    assert abs(at_mid["rotationAngle"].item() - 1.5) < 1e-5
    assert abs(at_mid["shiftX"].item() - 0.015) < 1e-5
    assert abs(at_mid["radialScaling"].item() - 1.0) < 1e-5

    # apply_to_dm syncs epoch k onto dm identically, and prior_loss penalizes jumps
    assert sched.prior_loss().item() > 0.0
    total_act = int(dm.totalAct.item())
    coefs = torch.randn(2, total_act, device=device, dtype=torch.float64)
    expected_opd = sched.forward_epoch(2, coefs).detach()
    sched.apply_to_dm(2)
    torch.testing.assert_close(dm(coefs), expected_opd, atol=1e-12, rtol=1e-12)

    # Constant schedule has zero random-walk prior loss
    sched_const = DMEpochSchedule(dm, num_epochs=3, active_params=("rotationAngle",))
    assert sched_const.prior_loss().item() == 0.0

