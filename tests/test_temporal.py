"""Tests for AI4AO.Temporal and Task 1.2 AI4AO.PSD discrete-equivalent ZOH helpers."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from AI4AO import (
    DMEpochSchedule,
    DeformableMirror,
    DropStaleRTCDelay,
    MarkovZOHActuatorEngine,
    ZOHExposureOutput,
    catmull_rom_interp,
    catmull_rom_weights,
)


# ---------------------------------------------------------------------------
# Independent 10,000-point composite Gauss-Legendre continuous ZOH ODE oracle
# ---------------------------------------------------------------------------


def _numerical_zoh_ode_quadrature(
    u_seq: torch.Tensor,
    A_seq: torch.Tensor,
    g_seq: torch.Tensor,
    *,
    order: int = 1,
    tau_rise: float = 0.0,
    omega_0: float = 2.4,
    zeta: float = 0.7,
    creep_alphas=None,
    creep_taus=None,
    d_exp: float = 1.0,
    lag_offset: float = 0.0,
    node_fracs=None,
    n_panels: int = 1000,
    gl_order: int = 10,
):
    """Independent 10,000-point (n_panels * gl_order) composite Gauss-Legendre
    numerical integration of the continuous-time ZOH ODE using torch.linalg.matrix_exp.
    """
    B, T, C = u_seq.shape
    assert u_seq.dtype == torch.float64

    blocks_F, blocks_B, blocks_C = [], [], []
    instantaneous = order == 1 and tau_rise == 0.0
    if order == 2:
        blocks_F.append(torch.tensor([[0.0, 1.0], [-(omega_0**2), -2.0 * zeta * omega_0]], dtype=torch.float64))
        blocks_B.append(torch.tensor([0.0, omega_0**2], dtype=torch.float64))
        blocks_C.append(torch.tensor([1.0, 0.0], dtype=torch.float64))
    elif not instantaneous:
        inv_t = 1.0 / tau_rise
        blocks_F.append(torch.tensor([[-inv_t]], dtype=torch.float64))
        blocks_B.append(torch.tensor([inv_t], dtype=torch.float64))
        blocks_C.append(torch.tensor([1.0], dtype=torch.float64))

    if creep_alphas is not None:
        for ap, tp in zip(creep_alphas, creep_taus):
            inv_tp = 1.0 / float(tp)
            blocks_F.append(torch.tensor([[-inv_tp]], dtype=torch.float64))
            blocks_B.append(torch.tensor([inv_tp], dtype=torch.float64))
            blocks_C.append(torch.tensor([float(ap)], dtype=torch.float64))

    dim = sum(b.shape[0] for b in blocks_F)
    if dim > 0:
        F_mat = torch.block_diag(*blocks_F)
        B_vec = torch.cat(blocks_B)
        C_vec = torch.cat(blocks_C)
        aug = torch.zeros((dim + 1, dim + 1), dtype=torch.float64)
        aug[:dim, :dim] = F_mat
        aug[:dim, dim] = B_vec
    else:
        aug = C_vec = None

    # Build 10,000 composite Gauss-Legendre points on [0, 1]
    gl_x, gl_w = np.polynomial.legendre.leggauss(gl_order)
    gl_x = 0.5 * (gl_x + 1.0)
    gl_w = 0.5 * gl_w
    panel_edges = np.linspace(0.0, 1.0, n_panels + 1)
    dp = 1.0 / n_panels
    pts_np = (panel_edges[:-1, None] + dp * gl_x[None, :]).reshape(-1)
    wts_np = np.broadcast_to(dp * gl_w[None, :], (n_panels, gl_order)).reshape(-1)
    pts_01 = torch.tensor(pts_np, dtype=torch.float64)
    wts_01 = torch.tensor(wts_np, dtype=torch.float64)

    def _adv_scalar(state, dt, u_val):
        if dim == 0 or dt <= 0.0:
            return state
        M = torch.linalg.matrix_exp(aug * dt)
        return M[:dim, :dim] @ state + M[:dim, dim : dim + 1] * u_val.unsqueeze(0)

    def _eval_batch_dts(state, dts, u_val):
        # dts: (N,) -> returns y: (N, C)
        N = dts.shape[0]
        y = u_val.unsqueeze(0).expand(N, C).clone() if instantaneous else torch.zeros((N, C), dtype=torch.float64)
        if dim > 0:
            M = torch.linalg.matrix_exp(aug.unsqueeze(0) * dts.view(N, 1, 1))
            st_q = torch.einsum("nij,jc->nic", M[:, :dim, :dim], state) + M[:, :dim, dim : dim + 1] * u_val.view(1, 1, C)
            y = y + torch.einsum("i,nic->nc", C_vec, st_q)
        return y

    means = torch.zeros((B, T, C), dtype=torch.float64)
    vars_ = torch.zeros((B, T, C), dtype=torch.float64)
    nodes_out = None if node_fracs is None else torch.zeros((B, T, len(node_fracs), C), dtype=torch.float64)

    for b in range(B):
        events = sorted(
            [(float(A_seq[b, i]), i, u_seq[b, i], float(g_seq[b, i])) for i in range(T)],
            key=lambda item: (item[0], item[1]),
        )
        for k in range(T):
            w_end = float(k + 1) - lag_offset
            w_start = w_end - d_exp

            # Re-integrate cleanly from t = 0 up to w_end to handle any lag_offset
            state = torch.zeros((dim, C), dtype=torch.float64)
            u_held = torch.zeros(C, dtype=torch.float64)
            t_cur = 0.0

            def _advance_plain(target):
                nonlocal state, u_held, t_cur
                for ev_A, _, ev_u, ev_g in events:
                    if ev_A < t_cur:
                        continue
                    if ev_A >= target:
                        break
                    state = _adv_scalar(state, ev_A - t_cur, u_held)
                    u_held = ev_g * ev_u + (1.0 - ev_g) * u_held
                    t_cur = ev_A
                if target > t_cur:
                    state = _adv_scalar(state, target - t_cur, u_held)
                    t_cur = target

            # Apply any events at A == 0 before starting if w_start > 0
            if w_start > 0.0:
                for ev_A, _, ev_u, ev_g in events:
                    if ev_A < w_start:
                        if ev_A > t_cur:
                            state = _adv_scalar(state, ev_A - t_cur, u_held)
                            t_cur = ev_A
                        u_held = ev_g * ev_u + (1.0 - ev_g) * u_held
                if w_start > t_cur:
                    state = _adv_scalar(state, w_start - t_cur, u_held)
                    t_cur = w_start

            # Collect sub-segments covering [w_start, w_end]
            segs = []
            if w_start < 0.0:
                z_end = min(0.0, w_end)
                segs.append((w_start, z_end, state.clone(), u_held.clone()))
                t_cur = z_end
            if w_end > 0.0:
                for ev_A, _, ev_u, ev_g in events:
                    if w_start > 0.0 and ev_A < w_start:
                        continue
                    if ev_A >= w_end:
                        break
                    if ev_A > t_cur:
                        segs.append((t_cur, ev_A, state.clone(), u_held.clone()))
                        state = _adv_scalar(state, ev_A - t_cur, u_held)
                        t_cur = ev_A
                    u_held = ev_g * ev_u + (1.0 - ev_g) * u_held
                if w_end > t_cur:
                    segs.append((t_cur, w_end, state.clone(), u_held.clone()))
                    state = _adv_scalar(state, w_end - t_cur, u_held)
                    t_cur = w_end

            # Evaluate 10,000 Gauss-Legendre points across each sub-segment
            all_y = []
            all_w = []
            for a_t, b_t, st0, uh0 in segs:
                dt_s = b_t - a_t
                if dt_s <= 0.0:
                    continue
                dts = pts_01 * dt_s
                y_s = _eval_batch_dts(st0, dts, uh0)
                all_y.append(y_s)
                all_w.append(wts_01 * (dt_s / d_exp))

            y_cat = torch.cat(all_y, dim=0)
            w_cat = torch.cat(all_w, dim=0).unsqueeze(-1)
            mean_k = (y_cat * w_cat).sum(dim=0)
            var_k = (((y_cat - mean_k.unsqueeze(0)) ** 2) * w_cat).sum(dim=0)
            means[b, k] = mean_k
            vars_[b, k] = var_k

            if node_fracs is not None:
                for q_idx, frac in enumerate(node_fracs):
                    t_q = w_start + float(frac) * d_exp
                    for s_i, (a_t, b_t, st0, uh0) in enumerate(segs):
                        is_last = s_i == len(segs) - 1
                        if t_q >= a_t and ((t_q <= b_t) if is_last else (t_q < b_t)):
                            val_q = _eval_batch_dts(st0, torch.tensor([t_q - a_t], dtype=torch.float64), uh0)[0]
                            nodes_out[b, k, q_idx] = val_q
                            break

    return means, vars_, nodes_out


# ---------------------------------------------------------------------------
# Catmull-Rom phantom-knot interpolation (Task 2.4)
# ---------------------------------------------------------------------------


def test_catmull_rom_weights_and_phantom_knot_linear_reproduction(device):
    """Linear phantom boundary knots reproduce linear ramps identically across [0, L - 1]."""
    dtype = torch.float32 if device.type == "mps" else torch.float64
    atol = 1e-6 if dtype == torch.float32 else 1e-12

    u = torch.linspace(0.0, 1.0, 21, device=device, dtype=dtype)
    w = catmull_rom_weights(u)
    assert w.shape == (21, 4)
    torch.testing.assert_close(w.sum(dim=-1), torch.ones_like(u), atol=atol, rtol=0.0)
    torch.testing.assert_close(
        catmull_rom_weights(torch.tensor(0.0, device=device, dtype=dtype)),
        torch.tensor([0.0, 1.0, 0.0, 0.0], device=device, dtype=dtype),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        catmull_rom_weights(torch.tensor(1.0, device=device, dtype=dtype)),
        torch.tensor([0.0, 0.0, 1.0, 0.0], device=device, dtype=dtype),
        atol=0.0,
        rtol=0.0,
    )

    # Full domain including boundary intervals [0, 1] and [L-2, L-1]
    knots = torch.tensor([2.0, 5.0, 8.0, 11.0], device=device, dtype=dtype)  # 3*x + 2
    q = torch.tensor([0.0, 0.15, 0.5, 0.85, 1.0, 1.4, 2.0, 2.35, 2.9, 3.0], device=device, dtype=dtype)
    out = catmull_rom_interp(knots, q, dim=0)
    torch.testing.assert_close(out, 3.0 * q + 2.0, atol=atol, rtol=0.0)

    # 2-knot linear ramp also reproduces identically
    knots2 = torch.tensor([1.0, 4.0], device=device, dtype=dtype)
    q2 = torch.tensor([0.0, 0.25, 0.6, 1.0], device=device, dtype=dtype)
    torch.testing.assert_close(catmull_rom_interp(knots2, q2, dim=0), 1.0 + 3.0 * q2, atol=atol, rtol=0.0)


# ---------------------------------------------------------------------------
# MarkovZOHActuatorEngine (Tasks 2.1 & 2.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_exp", [1.0, 0.75])
def test_markov_zoh_1st_order_plus_creep_matches_10k_quadrature_and_zero_preecho(d_exp):
    """Spec scenario: float64 (2, 8, totalAct) stream with non-uniform arrivals,
    1st-order tau_rise=0.65 + Prony creep (alpha_1=0.12, tau_1=8.0) matches
    10,000-point Gauss-Legendre ODE quadrature within atol=1e-12 and shows
    exact zero backward pre-echo (atol=1e-15) prior to command arrival."""
    torch.manual_seed(0)
    B, T, total_act = 2, 8, 5
    u_seq = torch.randn(B, T, total_act, dtype=torch.float64)
    # Batch 0 first command arrives at A_0 = 2.35 (frames 0 & 1 must be identically 0 -> zero pre-echo)
    # Batch 1 has non-uniform fractional arrivals including two arrivals within one frame
    A_seq = torch.tensor(
        [
            [2.35, 2.80, 3.60, 4.15, 5.40, 6.20, 7.10, 8.50],
            [0.30, 1.25, 1.85, 3.10, 4.55, 5.05, 6.75, 7.40],
        ],
        dtype=torch.float64,
    )
    g_seq = torch.ones_like(A_seq)
    node_fracs = [0.15, 0.5, 0.85]

    engine = MarkovZOHActuatorEngine(
        total_act=total_act,
        order=1,
        tau_rise=0.65,
        creep_alphas=[0.12],
        creep_taus=[8.0],
        d_exp=d_exp,
        dtype=torch.float64,
    )
    out = engine.unroll(u_seq, A_seq, preemption=g_seq, node_fracs=node_fracs)
    assert isinstance(out, ZOHExposureOutput)
    assert out.a_exp_mean.shape == (B, T, total_act)
    assert out.a_exp_var.shape == (B, T, total_act)
    assert out.a_nodes.shape == (B, T, 3, total_act)

    # Zero backward pre-echo on batch 0 frames 0 and 1 (windows [0, 1] and [1, 2] precede A_0 = 2.35)
    torch.testing.assert_close(out.a_exp_mean[0, :2], torch.zeros(2, total_act, dtype=torch.float64), atol=1e-15, rtol=0.0)
    torch.testing.assert_close(out.a_exp_var[0, :2], torch.zeros(2, total_act, dtype=torch.float64), atol=1e-15, rtol=0.0)
    torch.testing.assert_close(out.a_nodes[0, :2], torch.zeros(2, 3, total_act, dtype=torch.float64), atol=1e-15, rtol=0.0)

    ref_mean, ref_var, ref_nodes = _numerical_zoh_ode_quadrature(
        u_seq,
        A_seq,
        g_seq,
        order=1,
        tau_rise=0.65,
        creep_alphas=[0.12],
        creep_taus=[8.0],
        d_exp=d_exp,
        node_fracs=node_fracs,
    )
    torch.testing.assert_close(out.a_exp_mean, ref_mean, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(out.a_exp_var, ref_var, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(out.a_nodes, ref_nodes, atol=1e-12, rtol=1e-11)

    # Rolling-shutter lag_offsets also match shifted exposure windows within atol=1e-12
    lags = [0.0, 0.35]
    out_lag = engine.unroll(u_seq, A_seq, preemption=g_seq, lag_offsets=lags, node_fracs=node_fracs)
    assert out_lag.a_exp_mean.shape == (B, T, 2, total_act)
    ref_mean_lag, ref_var_lag, ref_nodes_lag = _numerical_zoh_ode_quadrature(
        u_seq,
        A_seq,
        g_seq,
        order=1,
        tau_rise=0.65,
        creep_alphas=[0.12],
        creep_taus=[8.0],
        d_exp=d_exp,
        lag_offset=0.35,
        node_fracs=node_fracs,
    )
    torch.testing.assert_close(out_lag.a_exp_mean[:, :, 1], ref_mean_lag, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(out_lag.a_exp_var[:, :, 1], ref_var_lag, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(out_lag.a_nodes[:, :, 1], ref_nodes_lag, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("zeta", [0.45, 1.0, 1.4])
def test_markov_zoh_2nd_order_and_creep_matches_10k_quadrature(zeta):
    """2nd-order underdamped (0.45), critically damped (1.0), and overdamped (1.4)
    modes + Prony creep match 10,000-point Gauss-Legendre ODE quadrature within atol=1e-12."""
    torch.manual_seed(7)
    B, T, total_act = 2, 6, 4
    u_seq = torch.randn(B, T, total_act, dtype=torch.float64)
    A_seq = torch.tensor(
        [
            [0.40, 1.35, 2.65, 3.20, 4.75, 5.10],
            [1.15, 2.25, 2.90, 4.05, 5.30, 6.20],
        ],
        dtype=torch.float64,
    )
    g_seq = torch.ones_like(A_seq)

    engine = MarkovZOHActuatorEngine(
        total_act=total_act,
        order=2,
        omega_0=2.4,
        zeta=zeta,
        creep_alphas=[0.10],
        creep_taus=[7.5],
        d_exp=0.85,
        dtype=torch.float64,
    )
    out = engine.unroll(u_seq, A_seq, preemption=g_seq, n_nodes=3)

    ref_mean, ref_var, _ = _numerical_zoh_ode_quadrature(
        u_seq,
        A_seq,
        g_seq,
        order=2,
        omega_0=2.4,
        zeta=zeta,
        creep_alphas=[0.10],
        creep_taus=[7.5],
        d_exp=0.85,
    )
    torch.testing.assert_close(out.a_exp_mean, ref_mean, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(out.a_exp_var, ref_var, atol=1e-12, rtol=1e-11)

    # Streaming step() matches unroll() identically on causal arrivals A_n >= n
    A_causal = torch.tensor(
        [
            [0.40, 1.35, 2.65, 3.20, 4.75, 5.10],
            [1.15, 2.25, 2.90, 4.05, 5.30, 6.20],
        ],
        dtype=torch.float64,
    )
    engine.reset()
    step_means, step_vars = [], []
    for t in range(T):
        st_out = engine.step(u_seq[:, t], A_causal[:, t])
        step_means.append(st_out.a_exp_mean)
        step_vars.append(st_out.a_exp_var)
    torch.testing.assert_close(torch.stack(step_means, dim=1), out.a_exp_mean, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(torch.stack(step_vars, dim=1), out.a_exp_var, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("order", [1, 2])
def test_markov_zoh_streaming_step_and_chunked_unroll_parity_with_lag_offsets_and_preemption(order):
    """Streaming step() and 2-chunk unroll(..., reset_state=False) with lag_offsets=[0.0, 0.35]
    and an active stall preemption crossing (A_m > A_{m+1}, preempt_sharpness=30.0) match
    full-trajectory unroll() within atol=1e-13 (both forward outputs and cross-chunk gradients)."""
    torch.manual_seed(13)
    B, T, C = 2, 7, 4
    u_full = torch.randn(B, T, C, dtype=torch.float64)
    # Causal arrivals A_n = n + d_n (d_n >= 0.5) with active stall crossings:
    # Batch 0: frame 1 stalls (A_1 = 3.60) and is overtaken by frame 2 (A_2 = 2.70)
    # Batch 1: frame 2 stalls (A_2 = 4.55) and is overtaken by frame 3 (A_3 = 3.65)
    A_full = torch.tensor(
        [
            [0.55, 3.60, 2.70, 3.80, 4.85, 5.90, 6.95],
            [0.60, 1.65, 4.55, 3.65, 4.70, 5.75, 6.80],
        ],
        dtype=torch.float64,
    )
    lags = [0.0, 0.35]
    eta = 30.0

    def _make_engine():
        if order == 1:
            return MarkovZOHActuatorEngine(
                total_act=C,
                order=1,
                tau_rise=0.55,
                creep_alphas=[0.12],
                creep_taus=[8.0],
                d_exp=0.85,
                preempt_sharpness=eta,
                dtype=torch.float64,
            )
        return MarkovZOHActuatorEngine(
            total_act=C,
            order=2,
            omega_0=2.3,
            zeta=0.5,
            creep_alphas=[0.08],
            creep_taus=[6.0],
            d_exp=0.85,
            preempt_sharpness=eta,
            dtype=torch.float64,
        )

    # 1. Full single-call unroll with live preemption
    eng_full = _make_engine()
    u_f = u_full.clone().requires_grad_(True)
    out_full = eng_full.unroll(u_f, A_full, lag_offsets=lags, n_nodes=3)
    loss_full = out_full.a_exp_mean.pow(2).sum() + out_full.a_exp_var.sum() + out_full.a_nodes.pow(2).sum()
    loss_full.backward()

    # Cross-check against explicit DropStaleRTCDelay.preemption_weights(A_full)
    delay_ref = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, preempt_sharpness=eta, dtype=torch.float64)
    g_ref = delay_ref.preemption_weights(A_full)
    eng_ref = _make_engine()
    out_ref = eng_ref.unroll(u_full, A_full, preemption=g_ref, lag_offsets=lags, n_nodes=3)
    torch.testing.assert_close(out_full.a_exp_mean, out_ref.a_exp_mean, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(out_full.a_exp_var, out_ref.a_exp_var, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(out_full.a_nodes, out_ref.a_nodes, atol=1e-13, rtol=1e-13)

    # 2. Frame-by-frame streaming step() with zero future lookahead
    eng_step = _make_engine()
    eng_step.reset()
    u_s = u_full.clone().requires_grad_(True)
    s_means, s_vars, s_nodes = [], [], []
    for t in range(T):
        st = eng_step.step(u_s[:, t], A_full[:, t], lag_offsets=lags, n_nodes=3)
        s_means.append(st.a_exp_mean)
        s_vars.append(st.a_exp_var)
        s_nodes.append(st.a_nodes)
    step_mean = torch.stack(s_means, dim=1)
    step_var = torch.stack(s_vars, dim=1)
    step_nodes = torch.stack(s_nodes, dim=1)
    torch.testing.assert_close(step_mean, out_full.a_exp_mean, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(step_var, out_full.a_exp_var, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(step_nodes, out_full.a_nodes, atol=1e-13, rtol=1e-13)
    (step_mean.pow(2).sum() + step_var.sum() + step_nodes.pow(2).sum()).backward()
    torch.testing.assert_close(u_s.grad, u_f.grad, atol=1e-12, rtol=1e-11)

    # 3. 2-chunk unroll(..., reset_state=False) split right across the stall crossing (T=3 + T=4)
    eng_chunk = _make_engine()
    eng_chunk.reset()
    u_c = u_full.clone().requires_grad_(True)
    c1 = eng_chunk.unroll(u_c[:, :3], A_full[:, :3], lag_offsets=lags, n_nodes=3, reset_state=False)
    c2 = eng_chunk.unroll(u_c[:, 3:], A_full[:, 3:], lag_offsets=lags, n_nodes=3, reset_state=False)
    chunk_mean = torch.cat((c1.a_exp_mean, c2.a_exp_mean), dim=1)
    chunk_var = torch.cat((c1.a_exp_var, c2.a_exp_var), dim=1)
    chunk_nodes = torch.cat((c1.a_nodes, c2.a_nodes), dim=1)
    torch.testing.assert_close(chunk_mean, out_full.a_exp_mean, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(chunk_var, out_full.a_exp_var, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(chunk_nodes, out_full.a_nodes, atol=1e-13, rtol=1e-13)
    (chunk_mean.pow(2).sum() + chunk_var.sum() + chunk_nodes.pow(2).sum()).backward()
    torch.testing.assert_close(u_c.grad, u_f.grad, atol=1e-12, rtol=1e-11)


def test_markov_zoh_instantaneous_limit_matches_static_dm(tiny_wfs_params, tiny_dm_params):
    """Spec scenario: instantaneous limit (tau_rise=0.0, n_creep=0) on float64 DM
    (Nres=12, Nactuator=5) at integer delay tau=1.0 matches static dm(u_{t-1}) within atol=1e-7 m."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, "cpu").double().eval()
    total_act = int(dm.totalAct.item())
    engine = MarkovZOHActuatorEngine(
        total_act=total_act,
        order=1,
        tau_rise=0.0,
        n_creep=0,
        d_exp=1.0,
        dm=dm,
        dtype=torch.float64,
    )
    assert engine.instantaneous

    torch.manual_seed(2)
    B, T = 2, 4
    u_seq = torch.randn(B, T, total_act, dtype=torch.float64)
    out = engine.unroll(u_seq, delay=1.0)
    opd_seq = engine.opd_from_exposure(out)

    # Frame 0 ([0, 1]) precedes A_0 = 1.0 -> zero OPD; frames t=1..3 match static dm(u_{t-1})
    torch.testing.assert_close(opd_seq[:, 0], torch.zeros_like(opd_seq[:, 0]), atol=1e-15, rtol=0.0)
    torch.testing.assert_close(out.a_exp_var, torch.zeros_like(out.a_exp_var), atol=1e-15, rtol=0.0)
    for t in range(1, T):
        expected_opd = dm(u_seq[:, t - 1])
        torch.testing.assert_close(opd_seq[:, t], expected_opd, atol=1e-7, rtol=0.0)


def test_markov_zoh_double_precision_gradcheck():
    """Double-precision torch.autograd.gradcheck (eps=1e-6, atol=1e-5, rtol=1e-4)
    across 1st-order, per-actuator 1st-order, 2nd-order (underdamped & critical),
    Prony creep, and active CACAO preemption crossings."""
    torch.manual_seed(11)
    B, T, C = 2, 4, 3
    u_seq = torch.randn(B, T, C, dtype=torch.float64, requires_grad=True)
    A_seq = torch.tensor(
        [
            [0.35, 1.45, 2.25, 3.60],
            [0.65, 1.20, 2.70, 3.30],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    # 1. 1st-order + Prony creep wrt (u_seq, A_seq, raw_tau_rise, raw_creep_alphas, raw_creep_taus)
    eng1 = MarkovZOHActuatorEngine(
        total_act=C, order=1, tau_rise=0.55, creep_alphas=[0.12], creep_taus=[6.0], d_exp=0.85, dtype=torch.float64
    )

    def fn_1st(u, A, r_tr, r_ca, r_ct):
        tr = F.softplus(r_tr)
        ca = F.softplus(r_ca)
        ct = F.softplus(r_ct) + eng1._POS_EPS
        out = eng1.unroll(u, A, n_nodes=2, tau_rise=tr, creep_alphas=ca, creep_taus=ct)
        return out.a_exp_mean, out.a_exp_var, out.a_nodes

    assert torch.autograd.gradcheck(
        fn_1st,
        (u_seq, A_seq, eng1.raw_tau_rise, eng1.raw_creep_alphas, eng1.raw_creep_taus),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. Per-actuator 1st-order tau_rise gradcheck
    eng_pa = MarkovZOHActuatorEngine(
        total_act=C, order=1, tau_rise=[0.3, 0.6, 0.9], per_actuator=True, dtype=torch.float64
    )

    def fn_pa(u, A, r_tr):
        out = eng_pa.unroll(u, A, tau_rise=F.softplus(r_tr))
        return out.a_exp_mean, out.a_exp_var

    assert torch.autograd.gradcheck(
        fn_pa, (u_seq, A_seq, eng_pa.raw_tau_rise), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 3. 2nd-order underdamped (zeta=0.45) and near-critical (zeta=1.0) + Prony creep
    for zeta_val in (0.45, 1.0):
        eng2 = MarkovZOHActuatorEngine(
            total_act=C,
            order=2,
            omega_0=2.4,
            zeta=zeta_val,
            creep_alphas=[0.1],
            creep_taus=[7.0],
            d_exp=0.9,
            dtype=torch.float64,
        )

        def fn_2nd(u, A, r_w0, r_z, r_ca, r_ct):
            w0 = F.softplus(r_w0) + eng2._POS_EPS
            z = F.softplus(r_z) + eng2._POS_EPS
            ca = F.softplus(r_ca)
            ct = F.softplus(r_ct) + eng2._POS_EPS
            out = eng2.unroll(u, A, n_nodes=2, omega_0=w0, zeta=z, creep_alphas=ca, creep_taus=ct)
            return out.a_exp_mean, out.a_exp_var, out.a_nodes

        assert torch.autograd.gradcheck(
            fn_2nd,
            (u_seq, A_seq, eng2.raw_omega_0, eng2.raw_zeta, eng2.raw_creep_alphas, eng2.raw_creep_taus),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 4. Preemption crossing: stalled command 0 arrives AFTER command 1 (A_0 > A_1) with active g_0 gradient
    delay_mod = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, preempt_sharpness=15.0, dtype=torch.float64)
    A_preempt = torch.tensor(
        [
            [1.65, 1.55, 2.40, 3.30],  # command 0 overtaken by command 1 (A_1 - A_0 = -0.10 -> g_0 ~ 0.18)
            [0.60, 1.35, 2.80, 2.70],  # command 2 overtaken by command 3
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    def fn_preempt(u, A):
        g = delay_mod.preemption_weights(A)
        out = eng1.unroll(u, A, preemption=g)
        return out.a_exp_mean, out.a_exp_var

    assert torch.autograd.gradcheck(fn_preempt, (u_seq, A_preempt), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_markov_zoh_float32_cpu_and_mps_no_float64():
    """Verify MarkovZOHActuatorEngine executes natively in float32 on CPU and MPS
    across 1st-order, 2nd-order, Prony creep, n_nodes, and lag_offsets with finite gradients."""
    devices = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        B, T, C = 2, 5, 4
        u = torch.randn(B, T, C, device=dev, dtype=torch.float32, requires_grad=True)
        A = torch.tensor([[0.4, 1.3, 2.5, 3.2, 4.4], [0.7, 1.6, 2.2, 3.5, 4.1]], device=dev, dtype=torch.float32)

        for cfg in (
            dict(order=1, tau_rise=0.0, n_creep=0),
            dict(order=1, tau_rise=0.6, creep_alphas=[0.1], creep_taus=[8.0]),
            dict(order=2, omega_0=2.2, zeta=0.45, creep_alphas=[0.08], creep_taus=[10.0]),
            dict(order=2, omega_0=2.2, zeta=1.0),
            dict(order=2, omega_0=2.2, zeta=1.5),
        ):
            eng = MarkovZOHActuatorEngine(total_act=C, device=dev, dtype=torch.float32, **cfg)
            out = eng.unroll(u, A, n_nodes=3, lag_offsets=[0.0, 0.25])
            assert out.a_exp_mean.dtype == torch.float32 and out.a_exp_mean.device.type == dev.type
            assert out.a_exp_var.dtype == torch.float32 and out.a_exp_var.device.type == dev.type
            assert out.a_nodes.dtype == torch.float32 and out.a_nodes.device.type == dev.type
            assert torch.isfinite(out.a_exp_mean).all()
            assert torch.isfinite(out.a_exp_var).all()
            assert torch.isfinite(out.a_nodes).all()
            loss = out.a_exp_mean.pow(2).sum() + out.a_exp_var.sum() + out.a_nodes.pow(2).sum()
            loss.backward()
            assert u.grad is not None and u.grad.dtype == torch.float32 and torch.isfinite(u.grad).all()
            u.grad = None


# ---------------------------------------------------------------------------
# DropStaleRTCDelay & Tridiagonal Markov Gaussian KL (Task 2.3)
# ---------------------------------------------------------------------------


def test_drop_stale_rtc_delay_stationary_moments_and_stall_preemption():
    """Spec scenario: T=5000, B=64 rollout matches analytical AR(1) mean/variance/autocorr,
    enforces d_t >= tau_min=0.5, and injected stall d_{t-1}=2.6, d_t=0.7 yields g_{t-1} < 0.05
    without delaying A_t."""
    torch.manual_seed(0)
    delay = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, mu_z=0.2, alpha=0.8, sigma_z=0.3, dtype=torch.float64)
    with torch.no_grad():
        A, g, d, z = delay.sample_trajectory(T=5000, batch_size=64, return_details=True)

    assert A.shape == (64, 5000)
    assert g.shape == (64, 5000)
    assert torch.all(d >= 0.5)

    # Measure empirical moments on second half of rollout
    z_half = z[:, 2500:]
    emp_mean = z_half.mean().item()
    emp_var = z_half.var(unbiased=True).item()
    z_c = z_half - emp_mean
    emp_ac1 = (z_c[:, :-1] * z_c[:, 1:]).mean().item() / emp_var

    expected_var = 0.3**2 / (1.0 - 0.8**2)
    assert abs(emp_mean - 0.2) < 0.03
    assert abs(emp_var - expected_var) / expected_var < 0.08
    assert abs(emp_ac1 - 0.8) < 0.04

    # Injected stall test: d_{t-1} = 2.6 frames followed by d_t = 0.7 frames
    t_idx = torch.arange(6, dtype=torch.float64)
    d_stall = torch.tensor([0.7, 0.7, 2.6, 0.7, 0.7, 0.7], dtype=torch.float64)
    A_stall = t_idx + d_stall
    g_stall = delay.preemption_weights(A_stall)
    assert A_stall[2].item() > A_stall[3].item()         # frame 2 stalled past frame 3
    assert A_stall[3].item() == pytest.approx(3.7)       # frame 3 is NOT delayed by frame 2
    assert g_stall[2].item() < 0.05                      # overtaken frame 2 suppressed
    assert g_stall[3].item() > 0.99                      # fresh frame 3 passes cleanly

    # Streaming step() matches floor and shapes
    delay.reset()
    a0, d0, z0 = delay.step(batch_size=4, return_z=True)
    a1, d1 = delay.step(batch_size=4)
    assert a0.shape == (4,) and torch.all(d0 >= 0.5) and torch.all(d1 >= 0.5)
    assert torch.all(a1 >= 1.5)


def test_drop_stale_rtc_delay_double_precision_gradcheck():
    """Spec scenario: fixed float64 eps (2, 8) passes gradcheck on (A, g) wrt (mu_z, raw_alpha, raw_sigma)."""
    torch.manual_seed(4)
    eps = torch.randn(2, 8, dtype=torch.float64)
    delay = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, mu_z=0.1, alpha=0.75, sigma_z=0.35, dtype=torch.float64)

    def fn(mu_z, raw_alpha, raw_sigma):
        orig = (delay.mu_z, delay.raw_alpha, delay.raw_sigma)
        try:
            delay._parameters["mu_z"] = mu_z
            delay._parameters["raw_alpha"] = raw_alpha
            delay._parameters["raw_sigma"] = raw_sigma
            return delay.sample_trajectory(8, eps=eps)
        finally:
            delay._parameters["mu_z"], delay._parameters["raw_alpha"], delay._parameters["raw_sigma"] = orig

    assert torch.autograd.gradcheck(
        fn, (delay.mu_z, delay.raw_alpha, delay.raw_sigma), eps=1e-6, atol=1e-5, rtol=1e-4
    )


def test_drop_stale_tridiagonal_markov_kl_vanishes_at_prior_and_no_variance_collapse():
    """Spec scenario: AR(1) prior (mu_z=0.1, alpha=0.85, sigma_z=0.35, T=32) gives
    KL == 0.0 within atol=1e-12 at exact Markov prior, strictly positive under perturbation,
    and optimizing (m, s, r) against KL exhibits zero interior variance collapse (rtol=1e-10)."""
    mu_z, alpha, sigma_z, T = 0.1, 0.85, 0.35, 32
    delay = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, mu_z=mu_z, alpha=alpha, sigma_z=sigma_z, dtype=torch.float64)
    v0 = sigma_z**2 / (1.0 - alpha**2)
    s0 = math.sqrt(v0)

    m_exact = torch.full((T,), mu_z, dtype=torch.float64)
    s_exact = torch.full((T,), sigma_z, dtype=torch.float64)
    s_exact[0] = s0
    r_exact = torch.full((T - 1,), alpha, dtype=torch.float64)

    kl_zero = delay.kl_divergence(m_exact, s_exact, r_exact)
    assert abs(kl_zero.item()) < 1e-12

    var_exact = delay.posterior_marginal_variance(s_exact, r_exact)
    torch.testing.assert_close(var_exact, torch.full((T,), v0, dtype=torch.float64), rtol=1e-12, atol=0.0)

    # Strictly positive under any perturbation of m, s, or r
    assert delay.kl_divergence(m_exact + 0.05, s_exact, r_exact).item() > 0.0
    assert delay.kl_divergence(m_exact, s_exact * 1.1, r_exact).item() > 0.0
    assert delay.kl_divergence(m_exact, s_exact, r_exact - 0.1).item() > 0.0
    # Mean-field diagonal (r=0) has strictly larger KL than Markov posterior at prior
    assert delay.kl_divergence(m_exact, s_exact, None).item() > 1.0

    # Optimize unconstrained (m, raw_s, raw_r) against KL alone -> zero interior variance collapse!
    torch.manual_seed(9)
    m_opt = (torch.randn(T, dtype=torch.float64) * 0.3).requires_grad_(True)
    raw_s_opt = (torch.randn(T, dtype=torch.float64) * 0.2 - 0.5).requires_grad_(True)
    raw_r_opt = (torch.randn(T - 1, dtype=torch.float64) * 0.2).requires_grad_(True)

    opt = torch.optim.LBFGS(
        [m_opt, raw_s_opt, raw_r_opt],
        lr=0.5,
        max_iter=300,
        tolerance_grad=1e-14,
        tolerance_change=0.0,
    )

    def closure():
        opt.zero_grad()
        s_p = F.softplus(raw_s_opt) + 1e-8
        r_p = torch.tanh(raw_r_opt)
        loss = delay.kl_divergence(m_opt, s_p, r_p)
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    with torch.no_grad():
        s_fit = F.softplus(raw_s_opt) + 1e-8
        r_fit = torch.tanh(raw_r_opt)
        kl_fit = delay.kl_divergence(m_opt, s_fit, r_fit)
        var_fit = delay.posterior_marginal_variance(s_fit, r_fit)
    assert kl_fit.item() < 1e-12
    torch.testing.assert_close(var_fit, torch.full((T,), v0, dtype=torch.float64), rtol=1e-10, atol=1e-12)

    # Gradcheck on kl_divergence and sample_posterior
    m_g = torch.randn(6, dtype=torch.float64, requires_grad=True)
    s_g = torch.full((6,), 0.4, dtype=torch.float64, requires_grad=True)
    r_g = torch.full((5,), 0.6, dtype=torch.float64, requires_grad=True)
    xi = torch.randn(6, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda m, s, r: delay.kl_divergence(m, s, r), (m_g, s_g, r_g), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(lambda m, s, r: delay.sample_posterior(m, s, r, xi=xi, return_arrivals=True), (m_g, s_g, r_g), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Float32 execution on CPU and MPS
    devices = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    for dev in devices:
        d32 = DropStaleRTCDelay(tau_min=0.5, tau_max=4.0, device=dev, dtype=torch.float32)
        A32, g32 = d32.sample_trajectory(16, batch_size=2)
        assert A32.dtype == torch.float32 and A32.device.type == dev.type
        assert g32.dtype == torch.float32 and g32.device.type == dev.type
        m32 = torch.zeros(16, device=dev, dtype=torch.float32)
        s32 = torch.full((16,), 0.3, device=dev, dtype=torch.float32)
        r32 = torch.full((15,), 0.7, device=dev, dtype=torch.float32)
        kl32 = d32.kl_divergence(m32, s32, r32)
        assert kl32.dtype == torch.float32 and kl32.device.type == dev.type and torch.isfinite(kl32)


# ---------------------------------------------------------------------------
# DMEpochSchedule: dynamic slots, C^1 Hermite at_time, Tangent IF (Task 2.4)
# ---------------------------------------------------------------------------


def test_dm_epoch_schedule_single_build_per_epoch_and_dynamic_slots(tiny_wfs_params, tiny_dm_params, monkeypatch):
    """Spec scenario: K=3 epochs varying rotationAngle, mechCoupling, and tau_rise
    calls MakeZonalModes once per epoch and backpropagates finite gradients only to
    that epoch's active spatial and dynamic slots."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, "cpu").double().eval()
    sched = DMEpochSchedule(
        dm,
        num_epochs=3,
        active_params=("rotationAngle", "mechCoupling", "tau_rise"),
    )
    sched.set_epoch_values("rotationAngle", [0.0, 1.5, 3.0])
    sched.set_epoch_values("mechCoupling", [0.30, 0.36, 0.42])
    sched.set_epoch_values("tau_rise", [0.3, 0.6, 0.9])

    calls = []
    orig_make = dm.MakeZonalModes

    def spy_make():
        calls.append(1)
        return orig_make()

    monkeypatch.setattr(dm, "MakeZonalModes", spy_make)

    total_act = int(dm.totalAct.item())
    u_batch = torch.randn(1, 10, total_act, dtype=torch.float64)
    engine = MarkovZOHActuatorEngine(total_act=total_act, order=1, tau_rise=0.5, dtype=torch.float64)

    # Propagate 10-frame batch through epoch 1 (both dynamic tau_rise and spatial IF_1)
    tau_k = sched.epoch_tau_rise(1)
    a_exp = engine.unroll(u_batch, delay=0.4, tau_rise=tau_k).a_exp_mean.squeeze(0)  # (10, totalAct)
    opd = sched.forward_epoch(1, a_exp)
    assert len(calls) == 1
    assert opd.shape == (10, dm.Nres, dm.Nres)

    opd.pow(2).sum().backward()
    for name in ("rotationAngle", "mechCoupling", "tau_rise"):
        grad = sched.epoch_params[name].grad
        assert grad is not None and torch.isfinite(grad).all()
        assert grad[1].abs().max().item() > 0.0
        assert torch.all(grad[0] == 0.0) and torch.all(grad[2] == 0.0)


def test_dm_epoch_schedule_nonuniform_c1_hermite_linear_reproduction_and_derivatives(tiny_wfs_params, tiny_dm_params):
    """Spec scenario: non-uniform t=[0, 5, 25, 45] s with linear drift reproduces
    linear ramps identically (atol=1e-10) even for nonlinearly transformed params
    (mechCoupling, tau_rise), and maintains continuous left/right time derivatives
    across non-uniform knots (rtol=1e-5)."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, "cpu").double().eval()

    # 1. Non-uniform knots with linear physical drift
    times_nu = [0.0, 5.0, 25.0, 45.0]
    sched = DMEpochSchedule(
        dm,
        num_epochs=4,
        active_params=("rotationAngle", "mechCoupling", "tau_rise"),
        epoch_times=times_nu,
    )
    sched.set_epoch_values("rotationAngle", [0.0, 0.5, 2.5, 4.5])    # 0.1 * t
    sched.set_epoch_values("mechCoupling", [0.20, 0.25, 0.45, 0.65]) # 0.20 + 0.01 * t
    sched.set_epoch_values("tau_rise", [0.20, 0.30, 0.70, 1.10])     # 0.20 + 0.02 * t

    q_times = torch.tensor([0.0, 2.5, 5.0 - 1e-4, 5.0, 5.0 + 1e-4, 15.0, 25.0, 35.0, 45.0], dtype=torch.float64)
    vals = sched.at_time(q_times)
    torch.testing.assert_close(vals["rotationAngle"], 0.1 * q_times, atol=1e-10, rtol=0.0)
    torch.testing.assert_close(vals["mechCoupling"], 0.20 + 0.01 * q_times, atol=1e-10, rtol=0.0)
    torch.testing.assert_close(vals["tau_rise"], 0.20 + 0.02 * q_times, atol=1e-10, rtol=0.0)

    # 2. Non-linear curve on non-uniform knots: C^1 derivative continuity across t=5.0 and t=25.0
    sched.set_epoch_values("rotationAngle", [0.0, 1.2, 2.1, 4.8])
    for knot_t in (5.0, 25.0):
        t_left = torch.tensor(knot_t - 1e-6, dtype=torch.float64, requires_grad=True)
        t_right = torch.tensor(knot_t + 1e-6, dtype=torch.float64, requires_grad=True)
        (d_left,) = torch.autograd.grad(sched.at_time(t_left)["rotationAngle"], t_left)
        (d_right,) = torch.autograd.grad(sched.at_time(t_right)["rotationAngle"], t_right)
        assert torch.isfinite(d_left) and torch.isfinite(d_right)
        torch.testing.assert_close(d_left, d_right, rtol=1e-5, atol=1e-7)

    # 3. Uniform knots t=[5, 15, 25, 35] s with [0, 1, 2, 3] deg
    sched_u = DMEpochSchedule(
        dm,
        num_epochs=4,
        active_params=("rotationAngle",),
        epoch_times=[5.0, 15.0, 25.0, 35.0],
    )
    sched_u.set_epoch_values("rotationAngle", [0.0, 1.0, 2.0, 3.0])
    q_u = torch.tensor([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0], dtype=torch.float64)
    torch.testing.assert_close(sched_u.at_time(q_u)["rotationAngle"], (q_u - 5.0) / 10.0, atol=1e-10, rtol=0.0)


def test_dm_epoch_schedule_tangent_if_interpolation_zero_builds_accuracy_and_gradcheck(
    tiny_wfs_params, tiny_dm_params, monkeypatch
):
    """Spec scenario: K=2 (rotationAngle=[0, 2] deg) precomputed tangents invoke
    MakeZonalModes 0 times across 10 intra-epoch queries, match exact rebuilt dm OPD
    at midpoint 1.0 deg within rtol=2e-2, and pass float64 gradcheck wrt t and a."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, "cpu").double().eval()
    sched = DMEpochSchedule(
        dm,
        num_epochs=2,
        active_params=("rotationAngle",),
        epoch_times=[0.0, 1.0],
    )
    sched.set_epoch_values("rotationAngle", [0.0, 2.0])
    sched.cache_epoch_tangents()

    # Spy on dm.MakeZonalModes during 10 intra-epoch queries -> must be 0 calls!
    calls = []
    orig_make = dm.MakeZonalModes

    def spy_make():
        calls.append(1)
        return orig_make()

    monkeypatch.setattr(dm, "MakeZonalModes", spy_make)

    total_act = int(dm.totalAct.item())
    torch.manual_seed(5)
    a = torch.randn(2, total_act, dtype=torch.float64)
    ts = torch.linspace(0.05, 0.95, 10, dtype=torch.float64, requires_grad=True)

    opds = [sched.forward_at_time(ts[i], a) for i in range(10)]
    assert len(calls) == 0

    loss_t = torch.stack(opds, dim=0).pow(2).sum()
    (grad_t,) = torch.autograd.grad(loss_t, ts)
    assert torch.isfinite(grad_t).all() and grad_t.abs().max().item() > 0.0

    # Compare tangent midpoint OPD (t=0.5 -> rotationAngle=1.0 deg) against exact rebuilt DM
    monkeypatch.setattr(dm, "MakeZonalModes", orig_make)
    opd_mid_tan = sched.forward_at_time(0.5, a)
    dm_ref = DeformableMirror(tiny_wfs_params(), tiny_dm_params, "cpu").double().eval()
    dm_ref.rotationAngle = torch.tensor([1.0], dtype=torch.float64)
    with torch.no_grad():
        dm_ref.MakeZonalModes()
        opd_mid_exact = dm_ref(a)
    rel_err = (opd_mid_tan - opd_mid_exact).norm() / opd_mid_exact.norm()
    assert rel_err.item() < 2e-2

    # Double-precision gradcheck wrt both t and a
    t_gc = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    a_gc = torch.randn(1, total_act, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t_in, a_in: sched.forward_at_time(t_in, a_in),
        (t_gc, a_gc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


# ---------------------------------------------------------------------------
# Dtype-clean AI4AO.PSD & exact discrete-equivalent ZOH transfer helper (Task 1.2)
# ---------------------------------------------------------------------------


def _simulate_steady_state_zoh_response(
    freq_hz,
    fs_hz,
    delay_frames,
    d_exp,
    *,
    tau_rise_frames=0.0,
    omega_0=None,
    zeta=None,
    creep_alphas=None,
    creep_taus=None,
    n_frames=400,
    n_quad=32,
):
    """Independent ground-truth numerical simulation of discrete commands
    u[n] = exp(j * omega * n) held via ZOH on [n + delay, n + 1 + delay),
    propagated through the continuous-time state-space ODE via torch.linalg.matrix_exp
    and integrated over [k - d_exp, k] with Gauss-Legendre quadrature."""
    omega = 2.0 * math.pi * freq_hz / fs_hz
    blocks_F = []
    blocks_B = []
    blocks_C = []
    instantaneous = omega_0 is None and tau_rise_frames == 0.0

    if omega_0 is not None:
        blocks_F.append(torch.tensor([[0.0, 1.0], [-(omega_0**2), -2.0 * zeta * omega_0]], dtype=torch.float64))
        blocks_B.append(torch.tensor([0.0, omega_0**2], dtype=torch.float64))
        blocks_C.append(torch.tensor([1.0, 0.0], dtype=torch.float64))
    elif not instantaneous:
        inv_t = 1.0 / tau_rise_frames
        blocks_F.append(torch.tensor([[-inv_t]], dtype=torch.float64))
        blocks_B.append(torch.tensor([inv_t], dtype=torch.float64))
        blocks_C.append(torch.tensor([1.0], dtype=torch.float64))

    if creep_alphas is not None:
        for a_p, t_p in zip(creep_alphas, creep_taus):
            inv_tp = 1.0 / t_p
            blocks_F.append(torch.tensor([[-inv_tp]], dtype=torch.float64))
            blocks_B.append(torch.tensor([inv_tp], dtype=torch.float64))
            blocks_C.append(torch.tensor([float(a_p)], dtype=torch.float64))

    dim = sum(b.shape[0] for b in blocks_F)
    if dim > 0:
        F_mat = torch.block_diag(*blocks_F)
        B_vec = torch.cat(blocks_B)
        C_vec = torch.cat(blocks_C)
        aug = torch.zeros((dim + 1, dim + 1), dtype=torch.float64)
        aug[:dim, :dim] = F_mat
        aug[:dim, dim] = B_vec
    else:
        aug = None
        C_vec = None

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_quad)
    gl_u = torch.tensor(0.5 * (gl_nodes + 1.0), dtype=torch.float64)
    gl_w = torch.tensor(0.5 * gl_weights, dtype=torch.float64)

    def _u_at(n_idx):
        if n_idx < 0:
            return torch.zeros(2, dtype=torch.float64)
        return torch.tensor([math.cos(omega * n_idx), math.sin(omega * n_idx)], dtype=torch.float64)

    def _advance(state, dt, u_val):
        if dim == 0 or dt == 0.0:
            return state
        M = torch.linalg.matrix_exp(aug * dt)
        return M[:dim, :dim] @ state + M[:dim, dim : dim + 1] * u_val.unsqueeze(0)

    def _y_from(state, u_val):
        y = torch.zeros(2, dtype=torch.float64)
        if instantaneous:
            y = y + u_val
        if dim > 0:
            y = y + C_vec @ state
        return y

    state = torch.zeros((dim, 2), dtype=torch.float64)
    t_cur = 0.0
    last_avg = None

    for k in range(1, n_frames + 1):
        w_start = k - d_exp
        w_end = float(k)

        n_lo = max(0, math.floor(t_cur - delay_frames) - 1)
        n_hi = math.ceil(w_end - delay_frames) + 1
        switches = [n + delay_frames for n in range(n_lo, n_hi + 1) if t_cur < n + delay_frames < w_end]

        pre_pts = [t_cur] + [ts for ts in switches if ts < w_start] + [w_start]
        for a, b in zip(pre_pts[:-1], pre_pts[1:]):
            mid = 0.5 * (a + b)
            u_hold = _u_at(math.floor(mid - delay_frames))
            state = _advance(state, b - a, u_hold)
        t_cur = w_start

        exp_pts = [w_start] + [ts for ts in switches if w_start < ts < w_end] + [w_end]
        acc = torch.zeros(2, dtype=torch.float64)
        for a, b in zip(exp_pts[:-1], exp_pts[1:]):
            dt_seg = b - a
            if dt_seg <= 0.0:
                continue
            mid = 0.5 * (a + b)
            u_hold = _u_at(math.floor(mid - delay_frames))
            for u_q, w_q in zip(gl_u, gl_w):
                s_q = _advance(state, float(u_q) * dt_seg, u_hold)
                acc = acc + (w_q * dt_seg) * _y_from(s_q, u_hold)
            state = _advance(state, dt_seg, u_hold)
        t_cur = w_end
        last_avg = acc / d_exp

    g_c = complex(float(last_avg[0]), float(last_avg[1])) * complex(
        math.cos(-omega * n_frames), math.sin(-omega * n_frames)
    )
    return torch.tensor(g_c, dtype=torch.complex128)


def test_psd_dtype_preservation_cpu_f64_and_mps_f32():
    """PSD frequency grids, transfer functions, NoiseTransferGain, PSDToScreen,
    and zoh_plant_transfer_function preserve float64/complex128 on CPU and
    float32/complex64 on CPU and MPS without any on-device float64 casts."""
    from AI4AO.PSD import (
        GetSpatialFrequencies,
        NoiseTransferGain,
        PSDToScreen,
        VonKarmanOPDPSD,
        closedLoopTransferFunction,
        noiseTransferFunction,
        openLoopTransferFunction,
        zoh_plant_transfer_function,
    )

    dF, fx64, fy64 = GetSpatialFrequencies(4.0, 16, device="cpu", dtype=torch.float64)
    assert fx64.dtype == torch.float64 and fy64.dtype == torch.float64
    psd64 = VonKarmanOPDPSD(fx64**2 + fy64**2, 0.15, 25.0)
    assert psd64.dtype == torch.float64
    scr64 = PSDToScreen(psd64, dF)
    assert scr64.dtype == torch.float64

    f64 = torch.tensor([0.0, 10.0, 125.0, 250.0], dtype=torch.float64)
    assert openLoopTransferFunction(f64, 500.0, 0.3, 0.99, 1.5).dtype == torch.complex128
    assert closedLoopTransferFunction(f64, 500.0, 0.3, 0.99, 1.5).dtype == torch.complex128
    assert noiseTransferFunction(f64, 500.0, 0.3, 0.99, 1.5).dtype == torch.complex128
    ntg64 = NoiseTransferGain(
        500.0,
        torch.tensor([0.2, 0.4], dtype=torch.float64),
        torch.tensor([0.99, 0.99], dtype=torch.float64),
        1.5,
    )
    assert ntg64.dtype == torch.float64

    zoh64 = zoh_plant_transfer_function(
        f64, 500.0, delay_frames=1.4, tau_rise_frames=0.5, d_exp=0.8,
        creep_alphas=[0.1], creep_taus=[1e4],
    )
    assert zoh64.dtype == torch.complex128
    assert torch.isfinite(zoh64.real).all() and torch.isfinite(zoh64.imag).all()

    devices = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        dF_d, fx32, fy32 = GetSpatialFrequencies(4.0, 16, device=dev)
        assert fx32.dtype == torch.float32 and fx32.device.type == dev.type
        psd32 = VonKarmanOPDPSD(fx32**2 + fy32**2, 0.15, 25.0)
        assert psd32.dtype == torch.float32
        scr32 = PSDToScreen(psd32, dF_d)
        assert scr32.dtype == torch.float32 and scr32.device.type == dev.type

        f32 = torch.tensor([0.0, 1e-5, 25.0, 350.0, 500.0], dtype=torch.float32, device=dev)
        assert openLoopTransferFunction(f32, 1000.0, 0.3, 0.99, 1.5).dtype == torch.complex64
        assert closedLoopTransferFunction(f32, 1000.0, 0.3, 0.99, 1.5).dtype == torch.complex64
        assert noiseTransferFunction(f32, 1000.0, 0.3, 0.99, 1.5).dtype == torch.complex64
        ntg32 = NoiseTransferGain(
            1000.0,
            torch.tensor([0.2, 0.4], dtype=torch.float32, device=dev),
            torch.tensor([0.99, 0.99], dtype=torch.float32, device=dev),
            1.5,
        )
        assert ntg32.dtype == torch.float32 and ntg32.device.type == dev.type

        g1 = zoh_plant_transfer_function(
            f32, 1000.0, delay_frames=1.35, tau_rise_frames=0.5, d_exp=0.75,
            creep_alphas=[0.12, 0.05], creep_taus=[8.0, 1e4],
        )
        assert g1.dtype == torch.complex64 and g1.device.type == dev.type
        assert torch.isfinite(g1.real).all() and torch.isfinite(g1.imag).all()

        for zeta_val in (0.35, 1.0, 1.5):
            g2 = zoh_plant_transfer_function(
                f32, 1000.0, delay_frames=1.35, d_exp=1.0,
                omega_0=2.2, zeta=zeta_val, creep_alphas=[0.08], creep_taus=[12.0],
            )
            assert g2.dtype == torch.complex64 and g2.device.type == dev.type
            assert torch.isfinite(g2.real).all() and torch.isfinite(g2.imag).all()


def test_zoh_plant_transfer_function_exact_discrete_and_ode_match():
    """Verify exact discrete-equivalent ZOH identities (including Nyquist |G|=1),
    exact DC limit with huge Prony creep, smooth critically-damped/overdamped
    transitions, continuous=True unaliased limits, and exact match (atol=1e-11)
    against independent steady-state continuous ODE + exposure quadrature."""
    from AI4AO.PSD import zoh_plant_transfer_function

    fs_hz = 1000.0
    freqs = torch.linspace(0.0, 500.0, 41, dtype=torch.float64)
    omega = 2.0 * math.pi * freqs / fs_hz

    g_unit = zoh_plant_transfer_function(freqs, fs_hz, delay_frames=0.0, tau_rise_frames=0.0, d_exp=1.0)
    torch.testing.assert_close(g_unit, torch.exp(-1j * omega), atol=1e-13, rtol=0.0)
    assert abs(g_unit[-1].abs().item() - 1.0) < 1e-14

    g_frac = zoh_plant_transfer_function(freqs, fs_hz, delay_frames=0.4, tau_rise_frames=0.0, d_exp=1.0)
    expected_frac = 0.6 * torch.exp(-1j * omega) + 0.4 * torch.exp(-2j * omega)
    torch.testing.assert_close(g_frac, expected_frac, atol=1e-13, rtol=0.0)

    f_dc = torch.tensor([0.0], dtype=torch.float64)
    alphas = torch.tensor([0.12, 0.05], dtype=torch.float64)
    taus_huge = torch.tensor([8.0, 1e4], dtype=torch.float64)
    expected_dc = torch.tensor([complex(1.0 + 0.12 + 0.05, 0.0)], dtype=torch.complex128)
    g_dc_1st = zoh_plant_transfer_function(
        f_dc, fs_hz, delay_frames=1.6, tau_rise_frames=0.65, d_exp=0.8,
        creep_alphas=alphas, creep_taus=taus_huge,
    )
    torch.testing.assert_close(g_dc_1st, expected_dc, atol=1e-12, rtol=0.0)

    for zeta_val in (0.35, 0.9999, 1.0, 1.0001, 1.6):
        g_dc_2nd = zoh_plant_transfer_function(
            f_dc, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=zeta_val,
            creep_alphas=alphas, creep_taus=taus_huge,
        )
        torch.testing.assert_close(g_dc_2nd, expected_dc, atol=1e-12, rtol=0.0)

    g_below = zoh_plant_transfer_function(freqs, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=1.0 - 1e-6)
    g_at = zoh_plant_transfer_function(freqs, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=1.0)
    g_above = zoh_plant_transfer_function(freqs, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=1.0 + 1e-6)
    torch.testing.assert_close(g_below, g_at, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_above, g_at, atol=1e-5, rtol=1e-5)

    f_high = 350.0
    f_high_t = torch.tensor(f_high, dtype=torch.float64)

    g_1st_exact = zoh_plant_transfer_function(
        f_high_t, fs_hz, delay_frames=1.35, tau_rise_frames=0.65, d_exp=0.75,
        creep_alphas=[0.12, 0.05], creep_taus=[6.0, 14.0],
    )
    g_1st_sim = _simulate_steady_state_zoh_response(
        f_high, fs_hz, delay_frames=1.35, d_exp=0.75,
        tau_rise_frames=0.65, creep_alphas=[0.12, 0.05], creep_taus=[6.0, 14.0],
        n_frames=500, n_quad=32,
    )
    torch.testing.assert_close(g_1st_exact, g_1st_sim, atol=1e-11, rtol=1e-11)

    for zeta_val in (0.35, 1.0, 1.5):
        g_2nd_exact = zoh_plant_transfer_function(
            f_high_t, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=zeta_val,
        )
        g_2nd_sim = _simulate_steady_state_zoh_response(
            f_high, fs_hz, delay_frames=1.35, d_exp=0.75, omega_0=2.2, zeta=zeta_val,
            n_frames=200, n_quad=32,
        )
        torch.testing.assert_close(g_2nd_exact, g_2nd_sim, atol=1e-11, rtol=1e-11)

    tau_rise = 0.8
    f_corner = torch.tensor([fs_hz / (2.0 * math.pi * tau_rise)], dtype=torch.float64)
    g_ref_c = zoh_plant_transfer_function(f_corner, fs_hz, 1.2, 0.0, 1.0, continuous=True)
    g_1st_c = zoh_plant_transfer_function(f_corner, fs_hz, 1.2, tau_rise, 1.0, continuous=True)
    h_fast_c = g_1st_c / g_ref_c
    torch.testing.assert_close(h_fast_c.abs(), torch.tensor([1.0 / math.sqrt(2.0)], dtype=torch.float64), atol=1e-13, rtol=0.0)
    torch.testing.assert_close(torch.angle(h_fast_c), torch.tensor([-math.pi / 4.0], dtype=torch.float64), atol=1e-13, rtol=0.0)

    omega_0, zeta = 2.0, 0.25
    f_peak = torch.tensor([fs_hz * omega_0 * math.sqrt(1.0 - 2.0 * zeta**2) / (2.0 * math.pi)], dtype=torch.float64)
    g_ref_p = zoh_plant_transfer_function(f_peak, fs_hz, 1.0, 0.0, 1.0, continuous=True)
    g_2nd_p = zoh_plant_transfer_function(f_peak, fs_hz, 1.0, d_exp=1.0, omega_0=omega_0, zeta=zeta, continuous=True)
    expected_peak = 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta**2))
    torch.testing.assert_close((g_2nd_p / g_ref_p).abs(), torch.tensor([expected_peak], dtype=torch.float64), atol=1e-13, rtol=0.0)

    with pytest.raises(ValueError, match="fs_hz"):
        zoh_plant_transfer_function(f_dc, 0.0, 1.0)
    with pytest.raises(ValueError, match="d_exp"):
        zoh_plant_transfer_function(f_dc, fs_hz, 1.0, d_exp=0.0)
    with pytest.raises(ValueError, match="d_exp"):
        zoh_plant_transfer_function(f_dc, fs_hz, 1.0, d_exp=1.5)
    with pytest.raises(ValueError, match="delay_frames"):
        zoh_plant_transfer_function(f_dc, fs_hz, -0.1)
    with pytest.raises(ValueError, match="omega_0"):
        zoh_plant_transfer_function(f_dc, fs_hz, 1.0, omega_0=2.0)
    with pytest.raises(ValueError, match="creep_alphas"):
        zoh_plant_transfer_function(f_dc, fs_hz, 1.0, creep_alphas=[0.1])
    with pytest.raises(ValueError, match="same number of terms"):
        zoh_plant_transfer_function(f_dc, fs_hz, 1.0, creep_alphas=[0.1, 0.2], creep_taus=[5.0])


def test_zoh_plant_transfer_function_double_precision_gradcheck():
    """Double-precision torch.autograd.gradcheck on discrete-equivalent G_ZOH
    wrt (delay_frames, tau_rise_frames, d_exp, omega_0, zeta, creep_alphas, creep_taus),
    covering omega = 0, tau_rise > 0, tau_rise = 0, and under/critically/over-damped 2nd-order."""
    from AI4AO.PSD import zoh_plant_transfer_function

    freqs = torch.tensor([0.0, 25.0, 150.0, 350.0, 500.0], dtype=torch.float64)
    fs_hz = 1000.0
    weights_re = torch.tensor([0.7, -0.3, 1.1, -0.5, 0.9], dtype=torch.float64)
    weights_im = torch.tensor([-0.4, 0.8, -0.2, 0.6, -1.2], dtype=torch.float64)

    def _scalar_proj(g):
        return (g.real * weights_re + g.imag * weights_im).sum()

    delay = torch.tensor(1.35, dtype=torch.float64, requires_grad=True)
    tau_rise = torch.tensor(0.65, dtype=torch.float64, requires_grad=True)
    d_exp = torch.tensor(0.85, dtype=torch.float64, requires_grad=True)
    alphas = torch.tensor([0.12, 0.05], dtype=torch.float64, requires_grad=True)
    taus = torch.tensor([8.0, 500.0], dtype=torch.float64, requires_grad=True)

    def fn_1st(d, tr, de, a, t):
        return _scalar_proj(
            zoh_plant_transfer_function(
                freqs, fs_hz, d, tau_rise_frames=tr, d_exp=de, creep_alphas=a, creep_taus=t
            )
        )

    assert torch.autograd.gradcheck(
        fn_1st, (delay, tau_rise, d_exp, alphas, taus), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    tau_rise_zero = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        fn_1st, (delay, tau_rise_zero, d_exp, alphas, taus), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    omega_0 = torch.tensor(2.3, dtype=torch.float64, requires_grad=True)

    def fn_2nd(d, de, w0, z, a, t):
        return _scalar_proj(
            zoh_plant_transfer_function(
                freqs, fs_hz, d, d_exp=de, omega_0=w0, zeta=z, creep_alphas=a, creep_taus=t
            )
        )

    for zeta_init in (0.42, 1.0, 1.5):
        zeta_t = torch.tensor(zeta_init, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            fn_2nd, (delay, d_exp, omega_0, zeta_t, alphas, taus), eps=1e-6, atol=1e-5, rtol=1e-4
        )


# ---------------------------------------------------------------------------
# TemporalPOLReconstructor, Small-Gain H_inf, Multi-Rate Fusion & CACAO Export (Task 5.3)
# ---------------------------------------------------------------------------


def test_temporal_pol_small_gain_prevents_divergence_under_plant_mismatch(
    tiny_wfs_params, tiny_dm_params, device
):
    """Spec scenario: nominal twin (tau_rise = 1.1 frames, g = 1.0) with
    Small-Gain gamma_sg = 0.80 vs unconstrained aggressive POL predictor
    (gamma_sg = None), both deployed on a mismatched sky plant
    (tau_rise = 0.2 frames, g = 1.35) for 200 frames.
    Constrained satisfies max_omega sigma_max(Q * Delta_G_max) <= 0.80 + 1e-3
    and remains bounded below open-loop RMS; unconstrained violates 1.0."""
    from AI4AO import (
        PyramidWFS,
        TemporalPOLReconstructor,
        synthesize_temporal_pol_reconstructor,
    )

    torch.manual_seed(31)
    n_modes = 4
    delay_nom = 1.0
    tau_rise_nom = 1.1
    tau_rise_sky = 0.2
    g_sky = 1.35

    # Synthetic open-loop modal sequence for Stage 1 synthesis
    T_fit = 160
    z_fit = torch.zeros((T_fit, 4, n_modes), device=device)
    z_cur = 0.3 * torch.randn(4, n_modes, device=device)
    for t in range(T_fit):
        z_cur = 0.96 * z_cur + 0.08 * torch.randn(4, n_modes, device=device)
        z_fit[t] = z_cur

    R_eye = torch.eye(n_modes, device=device)
    sg_kwargs = dict(
        delay_frames=delay_nom,
        tau_rise=tau_rise_nom,
        d_exp=1.0,
        g_range=(0.7, 1.35),
        tau_rise_range=(0.2, 1.4),
        delta_tau=0.25,
        wind_rank=0,
        n_vib=0,
        dm_preemphasis=True,
        n_iter=60,
        lr=5e-2,
    )

    rec_sg, info_sg = synthesize_temporal_pol_reconstructor(
        R_eye, z_fit, gamma_sg=0.80, **sg_kwargs
    )
    rec_unc, info_unc = synthesize_temporal_pol_reconstructor(
        R_eye, z_fit, gamma_sg=None, **sg_kwargs
    )

    peak_sg, _ = rec_sg.small_gain_peak(
        g_range=(0.7, 1.35), tau_rise_range=(0.2, 1.4), delta_tau=0.25
    )
    peak_unc, _ = rec_unc.small_gain_peak(
        g_range=(0.7, 1.35), tau_rise_range=(0.2, 1.4), delta_tau=0.25
    )
    assert float(peak_sg.item()) <= 0.80 + 1e-3, f"Small-Gain violated: {float(peak_sg):.4f}"
    assert float(peak_unc.item()) > 1.0, f"Unconstrained peak unexpectedly <= 1: {float(peak_unc):.4f}"

    # Verify 1-D scalar, 2-D diagonal, and 3-D matrix delta_G_max forms agree within atol=1e-6
    from AI4AO.Temporal import small_gain_envelope
    omegas_chk = torch.linspace(0.0, math.pi, 64, device=device)
    dG_1d = small_gain_envelope(
        omegas_chk,
        delay_nom=delay_nom,
        tau_rise_nom=tau_rise_nom,
        g_range=(0.7, 1.35),
        tau_rise_range=(0.2, 1.4),
        delta_tau=0.25,
    )
    dG_2d = dG_1d.unsqueeze(-1).expand(-1, n_modes)
    dG_3d = dG_1d[:, None, None] * torch.eye(n_modes, device=device).unsqueeze(0)
    pk_1d, spec_1d = rec_sg.small_gain_peak(n_omega=64, delta_G_max=dG_1d)
    pk_2d, spec_2d = rec_sg.small_gain_peak(n_omega=64, delta_G_max=dG_2d)
    pk_3d, spec_3d = rec_sg.small_gain_peak(n_omega=64, delta_G_max=dG_3d)
    torch.testing.assert_close(pk_2d, pk_1d, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(pk_3d, pk_1d, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(spec_3d, spec_1d, atol=1e-6, rtol=1e-5)

    # Roll out both reconstructors on the mismatched sky plant (tau_rise = 0.2, g = 1.35) for 200 frames
    T_eval = 200
    torch.manual_seed(99)
    z_atm = torch.zeros((T_eval, 2, n_modes), device=device)
    zc = 0.3 * torch.randn(2, n_modes, device=device)
    for t in range(T_eval):
        zc = 0.96 * zc + 0.08 * torch.randn(2, n_modes, device=device)
        z_atm[t] = zc
    ol_rms = float(z_atm[50:].pow(2).mean().sqrt().item())

    def _rollout_sky(rec: TemporalPOLReconstructor):
        rec.reset(batch_size=2)
        sky_eng = MarkovZOHActuatorEngine(total_act=n_modes, tau_rise=tau_rise_sky, device=device)
        a_sky = torch.zeros((2, n_modes), device=device)
        res_list = []
        with torch.no_grad():
            for t in range(T_eval):
                residual = z_atm[t] - a_sky
                res_list.append(residual)
                # Sky optical gain mismatch g = 1.35
                s_meas = g_sky * residual
                u_t = rec(s_meas)
                a_sky = sky_eng.step(u_t, delay=delay_nom).a_exp_mean
        res_t = torch.stack(res_list, dim=0)
        return float(res_t[50:].pow(2).mean().sqrt().item())

    rms_sg = _rollout_sky(rec_sg)
    rms_unc = _rollout_sky(rec_unc)
    assert math.isfinite(rms_sg) and rms_sg < ol_rms, (
        f"Small-Gain constrained RMS ({rms_sg:.4f}) not below open-loop RMS ({ol_rms:.4f})"
    )
    assert rms_sg < rms_unc, (
        f"Small-Gain constrained ({rms_sg:.4f}) did not outperform unconstrained ({rms_unc:.4f})"
    )


def test_temporal_pol_wind_and_45hz_vibration_and_cacao_export(
    tiny_wfs_params, tiny_dm_params, device
):
    """Spec scenario: closed-loop rollout (delay=1.6 frames, tau_rise=0.5 frames,
    1000 Hz) driven by frozen-flow cross-modal wind + 45 Hz tip-tilt vibration
    (0.2827 rad/frame). TemporalPOLReconstructor achieves >= 20% lower steady-state
    pupil residual nm RMS than static R_0 with tuned leaky-integrator gain, and
    exported CACAO matrices match stateful forward within atol = 1e-6."""
    from AI4AO import (
        PyramidWFS,
        TemporalPOLReconstructor,
        eval_exported_cacao,
    )

    torch.manual_seed(17)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=6, signedAmplitude=1e-5)

    wfs = PyramidWFS(wfs_params, device).eval()
    dm = DeformableMirror(wfs_params, dm_params, device).eval()
    n_modes = 6
    M2C = dm.MakeZernikeM2C(n_modes)
    with torch.no_grad():
        wfs.BuildReferenceIntensity()
        wfs.BuildReconstructionMatrix(dm(M2C.T))

    delay_frames = 1.6
    tau_rise = 0.5
    omega_vib = 2.0 * math.pi * 45.0 / 1000.0  # 0.282743 rad/frame

    # Generate correlated cross-modal wind + 45 Hz tip-tilt vibration sequences
    def _gen_modal_turbulence(T: int, B: int, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)
        # Mild rotational wind advection coupling adjacent mode pairs
        A_wind = torch.eye(n_modes) * 0.96
        for k in range(0, n_modes - 1, 2):
            A_wind[k, k + 1] = 0.12
            A_wind[k + 1, k] = -0.12
        A_wind = A_wind.to(device=device)

        z_atm = 0.15 * torch.randn((B, n_modes), generator=g).to(device=device)
        t_grid = torch.arange(T, device=device, dtype=torch.float32)
        phase0 = 2.0 * math.pi * torch.rand((B, 1), generator=g).to(device=device)
        vib_sig = 0.35 * torch.sin(omega_vib * t_grid.unsqueeze(0) + phase0)  # (B, T)

        seq = []
        for t in range(T):
            z_atm = z_atm @ A_wind.T + 0.04 * torch.randn((B, n_modes), generator=g).to(device=device)
            z_tot = z_atm.clone()
            z_tot[:, 0] = z_tot[:, 0] + vib_sig[:, t]
            seq.append(z_tot)
        return torch.stack(seq, dim=0)  # (T, B, n_modes)

    z_train = _gen_modal_turbulence(T=240, B=4, seed=10)
    z_eval = _gen_modal_turbulence(T=180, B=2, seed=20)

    rec = TemporalPOLReconstructor.from_twin(
        wfs,
        dm,
        M2C,
        delay_frames=delay_frames,
        tau_rise=tau_rise,
        wind_rank=4,
        n_vib=1,
        vib_omegas=[omega_vib],
        vib_radii=[0.996],
        vib_modes=[0],
        gamma_sg=0.80,
    )
    info = rec.fit_stage1(
        z_train,
        gamma_sg=0.80,
        g_range=(0.8, 1.2),
        tau_rise_range=(0.3, 0.8),
        delta_tau=0.2,
        n_iter=90,
        lr=4e-2,
    )
    assert info["small_gain_peak"] <= 0.80 + 1e-3

    pupil_mask = wfs.pupil.bool()

    def _run_closed_loop(use_temporal: bool, gain_static: float = 0.3):
        T_e, B_e, _ = z_eval.shape
        eng = MarkovZOHActuatorEngine(
            total_act=int(dm.totalAct.item()), tau_rise=tau_rise, device=device
        )
        opd_dm = torch.zeros((B_e, wfs.Nres, wfs.Nres), device=device)
        z_ctrl = torch.zeros((B_e, n_modes), device=device)
        if use_temporal:
            rec.reset(batch_size=B_e)
        rms_vals = []
        frames_log = []
        u_log = []
        with torch.no_grad():
            for t in range(T_e):
                opd_atm = dm(z_eval[t] @ M2C.T)
                res_opd = opd_atm - opd_dm
                if t >= 60:
                    rp = res_opd[:, pupil_mask]
                    rp = rp - rp.mean(dim=-1, keepdim=True)
                    rms_vals.append(float(rp.pow(2).mean().sqrt().item() * 1e9))
                frames = wfs(res_opd)
                frames_log.append(frames)
                if use_temporal:
                    u_modal = rec(frames)
                    u_log.append(u_modal)
                else:
                    z_rec = wfs.GetReconstructedOPD(frames)
                    z_ctrl = 0.99 * z_ctrl + gain_static * z_rec
                    u_modal = z_ctrl
                a_eff = eng.step(u_modal @ M2C.T, delay=delay_frames).a_exp_mean
                opd_dm = dm(a_eff)
        return sum(rms_vals) / len(rms_vals), torch.stack(frames_log, dim=0), (
            torch.stack(u_log, dim=0) if u_log else None
        )

    best_static_rms = min(
        _run_closed_loop(use_temporal=False, gain_static=g)[0]
        for g in (0.15, 0.25, 0.35, 0.45)
    )
    pol_rms, frames_seq, u_stateful = _run_closed_loop(use_temporal=True)
    reduction = (best_static_rms - pol_rms) / best_static_rms
    assert reduction >= 0.20, (
        f"TemporalPOLReconstructor ({pol_rms:.2f} nm) did not beat best static R_0 "
        f"({best_static_rms:.2f} nm) by >= 20% (reduction={100*reduction:.1f}%)"
    )

    # Exact CACAO LTI matrix export parity against stateful forward (atol = 1e-6)
    cacao = rec.export_cacao_matrices(n_taps=16)
    u_exported = eval_exported_cacao(cacao, frames_seq)
    torch.testing.assert_close(u_exported, u_stateful, atol=1e-6, rtol=1e-5)


def test_temporal_pol_async_delayed_boxcar_slow_sensor_fusion(
    tiny_wfs_params, tiny_zernike_wfs_params, tiny_dm_params, device
):
    """Spec scenario: fast PyramidWFS (1000 Hz) paired with asynchronous slow
    ZernikeWFS low-order channel integrating over K_exp = 8 fast frames and
    arriving with staleness delta_t = 3 frames under an injected 80 nm RMS
    low-order NCPA/drift offset -> converges below 15 nm RMS without oscillation."""
    from AI4AO import PyramidWFS, TemporalPOLReconstructor, ZernikeWFS

    torch.manual_seed(23)
    fast_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    slow_params = dict(
        tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=False),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=6, signedAmplitude=1e-5)

    fast_wfs = PyramidWFS(fast_params, device).eval()
    slow_wfs = ZernikeWFS(slow_params, device).eval()
    dm = DeformableMirror(fast_params, dm_params, device).eval()

    n_modes = 6
    n_slow = 4  # Low-order Zernike modes tracked by slow truth sensor
    M2C = dm.MakeZernikeM2C(n_modes)
    M2C_slow = M2C[:, :n_slow]

    with torch.no_grad():
        fast_wfs.BuildReferenceIntensity()
        fast_wfs.BuildReconstructionMatrix(dm(M2C.T))
        slow_wfs.BuildReferenceIntensity()
        slow_wfs.BuildReconstructionMatrix(dm(M2C_slow.T))

    # Build 80 nm RMS low-order NCPA offset in science / slow-WFS path (invisible to fast WFS)
    pupil_mask = fast_wfs.pupil.bool()
    z_ncpa_dir = torch.tensor([[0.6, -0.5, 0.4, -0.3]], device=device)
    with torch.no_grad():
        ncpa_opd_raw = dm(z_ncpa_dir @ M2C_slow.T)
        np_p = ncpa_opd_raw[:, pupil_mask]
        raw_rms_nm = float((np_p - np_p.mean()).pow(2).mean().sqrt().item() * 1e9)
        scale_80nm = 80.0 / raw_rms_nm
        z_ncpa = z_ncpa_dir * scale_80nm
        opd_ncpa = dm(z_ncpa @ M2C_slow.T)  # exact 80 nm RMS over pupil

    K_exp = 8
    delta_t = 3
    delay_frames = 1.2
    tau_rise = 0.4

    rec = TemporalPOLReconstructor.from_twin(
        fast_wfs,
        dm,
        M2C,
        delay_frames=delay_frames,
        tau_rise=tau_rise,
        wind_rank=0,
        n_vib=0,
        init_rho=0.95,
        init_k_fast=0.5,
        dm_preemphasis=False,
        gamma_sg=0.80,
        history_horizon=K_exp + delta_t + 8,
    )
    rec.configure_slow_sensor(
        R_slow=slow_wfs.reconstructionMatrix.T,
        slow_ref_signal=slow_wfs.reference_intensity,
        slow_mode_indices=list(range(n_slow)),
        slow_gain=0.65,
    )
    rec.reset(batch_size=1)

    eng = MarkovZOHActuatorEngine(
        total_act=int(dm.totalAct.item()), tau_rise=tau_rise, device=device
    )

    T = 120
    opd_dm = torch.zeros((1, fast_wfs.Nres, fast_wfs.Nres), device=device)
    z_atm = torch.zeros((1, n_modes), device=device)
    # Pending slow-sensor boxcar frames: list of (deliver_at_tick, integrated_frame)
    pending_slow: list[tuple[int, torch.Tensor]] = []
    boxcar_buf: list[torch.Tensor] = []
    sci_rms_nm = []

    with torch.no_grad():
        for t in range(T):
            # Mild low-order atmosphere + constant 80 nm NCPA on science/slow path
            z_atm = 0.96 * z_atm + 0.005 * torch.randn((1, n_modes), device=device)
            opd_atm = dm(z_atm @ M2C.T)

            res_fast = opd_atm - opd_dm
            res_sci = opd_atm + opd_ncpa - opd_dm

            # Measure low-order science residual RMS in nm
            rp = res_sci[:, pupil_mask]
            rp = rp - rp.mean(dim=-1, keepdim=True)
            sci_rms_nm.append(float(rp.pow(2).mean().sqrt().item() * 1e9))

            # Fast 1000 Hz PyramidWFS tick
            f_fast = fast_wfs(res_fast)
            # Slow ZernikeWFS integrates science path over K_exp frames
            boxcar_buf.append(slow_wfs(res_sci))
            if len(boxcar_buf) == K_exp:
                s_boxcar = torch.stack(boxcar_buf, dim=0).mean(dim=0)
                boxcar_buf.clear()
                pending_slow.append((t + delta_t, s_boxcar))

            # Deliver asynchronous slow measurement when staleness delta_t elapses
            ready = [item for item in pending_slow if item[0] == t]
            pending_slow = [item for item in pending_slow if item[0] != t]
            for _, s_ready in ready:
                rec.update_slow(s_ready, boxcar_steps=K_exp, staleness=delta_t)

            u_modal = rec(f_fast)
            a_eff = eng.step(u_modal @ M2C.T, delay=delay_frames).a_exp_mean
            opd_dm = dm(a_eff)

    # Initial science residual starts near 80 nm; steady-state converges < 15 nm without oscillation
    assert sci_rms_nm[0] > 70.0
    steady_tail = sci_rms_nm[-30:]
    mean_steady = sum(steady_tail) / len(steady_tail)
    max_steady = max(steady_tail)
    assert mean_steady < 15.0, f"Steady-state science residual {mean_steady:.2f} nm >= 15 nm"
    assert max_steady < 20.0, f"Oscillation detected in steady tail: max={max_steady:.2f} nm"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_temporal_pol_reconstructor_mps_float32():
    """TemporalPOLReconstructor forward, small_gain_peak, fit_stage1, and CACAO export
    run cleanly on Apple Silicon MPS in float32 with zero on-device float64 outputs."""
    from AI4AO import TemporalPOLReconstructor, eval_exported_cacao

    mps = torch.device("mps")
    torch.manual_seed(5)
    R = torch.randn(4, 16, device=mps, dtype=torch.float32) * 0.1
    rec = TemporalPOLReconstructor(
        R, delay_frames=1.4, tau_rise=0.5, wind_rank=2, n_vib=1, gamma_sg=0.80, device=mps, dtype=torch.float32
    )
    z_seq = torch.randn(30, 2, 4, device=mps, dtype=torch.float32) * 0.1
    info = rec.fit_stage1(z_seq, n_iter=5, gamma_sg=0.80)
    assert info["small_gain_peak"] <= 0.80 + 1e-3

    rec.reset(batch_size=2)
    sigs = torch.randn(8, 2, 16, device=mps, dtype=torch.float32)
    outs = torch.stack([rec(sigs[t]) for t in range(8)], dim=0)
    assert outs.device.type == "mps" and outs.dtype == torch.float32
    cacao = rec.export_cacao_matrices(n_taps=6)
    u_exp = eval_exported_cacao(cacao, sigs)
    assert u_exp.device.type == "mps" and u_exp.dtype == torch.float32
    torch.testing.assert_close(u_exp, outs, atol=1e-5, rtol=1e-4)

