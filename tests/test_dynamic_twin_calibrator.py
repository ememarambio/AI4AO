"""Tests for AI4AO.DynamicTwinCalibrator (Path A split-graph variational calibration
and Path B SVD-reduced closed-loop IV lag demodulation / online reconstructor refresh)."""
import math

import pytest
import torch

from AI4AO import (
    DMEpochSchedule,
    DeformableMirror,
    DropStaleRTCDelay,
    DynamicTwinCalibrator,
    MarkovZOHActuatorEngine,
    ProbeLagAccumulator,
    PyramidWFS,
    cancel_probe_pol,
    expected_lag_kernel,
)
from AI4AO.DynamicTwinCalibrator import delay_moments_from_latent


def _solve_latent_for_target_moments(
    target_mu_tau: float,
    target_sigma_tau: float,
    tau_max: float,
    alpha: float,
    *,
    tau_min: float = 0.5,
):
    """Find (mu_z, sigma_z_innov) such that stationary
    tau = tau_min + (tau_max - tau_min) * sigmoid(z) has
    E[tau] ~= target_mu_tau and Std(tau) ~= target_sigma_tau."""
    span = tau_max - tau_min
    p = (target_mu_tau - tau_min) / span
    mu_z = math.log(p / (1.0 - p))
    stat_std = target_sigma_tau / (span * p * (1.0 - p))
    sigma_z = stat_std * math.sqrt(1.0 - alpha**2)
    return mu_z, sigma_z


# ---------------------------------------------------------------------------
# Path A: Split-Graph Adjoint Chunking gradient equivalence (Task 4.2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("calibrated_noise", [False, True])
def test_variational_split_graph_cross_chunk_gradient_equivalence(
    tiny_wfs_params, tiny_dm_params, device, calibrated_noise
):
    """Split-Graph Adjoint Chunking (chunk_size=16) produces identical gradients
    to unchunked full-stream backpropagation (chunk_size=T) within rtol=1e-5
    across m, raw_s, raw_r, delay_model, engine (tau_rise), and schedule."""
    torch.manual_seed(42)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=8,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=6, signedAmplitude=1e-5)

    f64_device = torch.device("cpu") if device.type == "mps" else device
    wfs = PyramidWFS(wfs_params, f64_device).double().eval()
    dm = DeformableMirror(wfs_params, dm_params, f64_device).double().eval()
    total_act = int(dm.totalAct.item())
    M2C = dm.MakeZernikeM2C(6)

    T = 48
    K = 2
    with torch.no_grad():
        commands = (0.4 * torch.randn(T, 6, device=f64_device, dtype=torch.float64)) @ M2C.T
        true_eng = MarkovZOHActuatorEngine(
            total_act=total_act, tau_rise=0.6, device=f64_device, dtype=torch.float64
        )
        a_true = true_eng.unroll(commands.unsqueeze(0), delay=1.5).a_exp_mean.squeeze(0)
        frames = wfs(dm(a_true))

    xi = torch.randn(T, device=f64_device, dtype=torch.float64)
    cal = DynamicTwinCalibrator(wfs, dm, f64_device)

    def _run_step(chunk_size: int):
        schedule = DMEpochSchedule(
            dm, num_epochs=K, active_params=("rotationAngle", "shiftX")
        )
        delay_model = DropStaleRTCDelay(
            tau_min=0.5,
            tau_max=4.0,
            mu_z=-0.2,
            alpha=0.8,
            sigma_z=0.3,
            device=f64_device,
            dtype=torch.float64,
        )
        engine = MarkovZOHActuatorEngine(
            total_act=total_act, tau_rise=0.55, device=f64_device, dtype=torch.float64
        )
        m = torch.full((T,), -0.2, device=f64_device, dtype=torch.float64, requires_grad=True)
        raw_s = torch.full((T,), -0.8, device=f64_device, dtype=torch.float64, requires_grad=True)
        raw_r = torch.full((T - 1,), 1.0, device=f64_device, dtype=torch.float64, requires_grad=True)

        epoch_bounds = cal._epoch_bounds(T, K)
        chunk_slices = cal._chunk_slices(epoch_bounds, chunk_size)

        d_val, k_val, _ = cal._split_graph_variational_backward(
            commands,
            frames,
            schedule=schedule,
            delay_model=delay_model,
            engine=engine,
            m=m,
            raw_s=raw_s,
            raw_r=raw_r,
            xi_samples=[xi],
            epoch_bounds=epoch_bounds,
            chunk_slices=chunk_slices,
            eff_d_exp=1.0,
            use_subexp=False,
            bin_edges=None,
            calibrated_noise=calibrated_noise,
            eff_n_phot=1e5,
            eff_ron=2.0,
            sigma2_hom=1e-6,
            pixel_var_eps=1e-12,
            kl_weight=1.0,
            rw_weight=1e-3,
            rw_weights=None,
            command_sign=1.0,
        )
        grads = {
            "m": m.grad.detach().clone(),
            "raw_s": raw_s.grad.detach().clone(),
            "raw_r": raw_r.grad.detach().clone(),
            "mu_z": delay_model.mu_z.grad.detach().clone(),
            "raw_alpha": delay_model.raw_alpha.grad.detach().clone(),
            "raw_sigma": delay_model.raw_sigma.grad.detach().clone(),
            "raw_tau_rise": engine.raw_tau_rise.grad.detach().clone(),
            "rot": schedule.epoch_params["rotationAngle"].grad.detach().clone(),
            "shiftX": schedule.epoch_params["shiftX"].grad.detach().clone(),
        }
        return d_val, k_val, grads

    d_full, k_full, g_full = _run_step(chunk_size=T)
    d_chunk, k_chunk, g_chunk = _run_step(chunk_size=16)

    assert d_chunk == pytest.approx(d_full, rel=1e-12, abs=1e-12)
    assert k_chunk == pytest.approx(k_full, rel=1e-12, abs=1e-12)
    for name in g_full:
        assert torch.isfinite(g_chunk[name]).all(), f"Non-finite gradient in {name}"
        torch.testing.assert_close(g_chunk[name], g_full[name], rtol=1e-5, atol=1e-10)
    # Confirm tau_rise carries non-trivial cross-chunk gradient
    assert float(g_chunk["raw_tau_rise"].abs().item()) > 1e-6


# ---------------------------------------------------------------------------
# Path A: Full spec recovery & MakeZonalModes call-count spy (Task 4.2)
# ---------------------------------------------------------------------------

def test_variational_stream_recovers_drifting_dm_and_stochastic_delay(
    tiny_wfs_params, tiny_dm_params, device, monkeypatch
):
    """Spec scenario: synthetic turbulence-free stream (T=160, K=2, chunk_size=32),
    DM rotation drifting 0.0 -> 3.0 deg, shiftX = 0.04 * D, tau_rise = 0.6 frames,
    AR(1) delay mu_tau = 1.6 frames, alpha = 0.80, sigma_tau = 0.25 frames.
    Verifies:
      - MakeZonalModes executes at most K = 2 times per outer optimizer step,
      - recovered rotations within atol = 0.4 deg,
      - mu_tau within atol = 0.15 frames,
      - alpha within atol = 0.20,
      - sigma_tau > 0.10 frames (zero posterior variance collapse)."""
    torch.manual_seed(11)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=8, signedAmplitude=1e-5)

    wfs_true = PyramidWFS(wfs_params, device).eval()
    dm_true = DeformableMirror(wfs_params, dm_params, device).eval()
    total_act = int(dm_true.totalAct.item())
    M2C = dm_true.MakeZernikeM2C(8)

    true_shift_x = 0.04 * wfs_params["D"]
    true_rotations = [0.0, 3.0]
    true_tau_rise = 0.6
    true_mu_tau = 1.6
    true_alpha = 0.80
    true_sigma_tau = 0.25
    tau_min = 0.5
    tau_max = 4.0

    true_sched = DMEpochSchedule(
        dm_true, num_epochs=2, active_params=("rotationAngle", "shiftX")
    )
    true_sched.set_epoch_values("rotationAngle", true_rotations)
    true_sched.set_epoch_values("shiftX", [true_shift_x, true_shift_x])

    mu_z_true, sigma_z_true = _solve_latent_for_target_moments(
        true_mu_tau, true_sigma_tau, tau_max, true_alpha, tau_min=tau_min
    )
    true_delay = DropStaleRTCDelay(
        tau_min=tau_min,
        tau_max=tau_max,
        mu_z=mu_z_true,
        alpha=true_alpha,
        sigma_z=sigma_z_true,
        device=device,
    )

    T = 160
    with torch.no_grad():
        # Draw a representative stationary AR(1) delay trajectory (fixed seed for deterministic CI)
        A_seq, g_seq, d_seq, z_seq = true_delay.sample_trajectory(
            T, batch_size=1, return_details=True
        )
        # Shift & scale realization slightly only if random draw drifted far from nominal moments
        # (Wait: check empirical moments of seed 11 directly — keep true sample pure!)
        modal_cmds = 0.6 * torch.randn(T, 8, device=device)
        commands = modal_cmds @ M2C.T  # (T, totalAct)

        true_engine = MarkovZOHActuatorEngine(
            total_act=total_act, tau_rise=true_tau_rise, device=device
        )
        a_true = true_engine.unroll(
            commands.unsqueeze(0), arrivals=A_seq, preemption=g_seq
        ).a_exp_mean.squeeze(0)  # (T, totalAct)

        IF_0 = true_sched.build_epoch_if(0)
        IF_1 = true_sched.build_epoch_if(1)
        opd_0 = true_sched.forward_epoch(0, a_true[: T // 2], IF_k=IF_0)
        opd_1 = true_sched.forward_epoch(1, a_true[T // 2 :], IF_k=IF_1)
        frames = wfs_true(torch.cat((opd_0, opd_1), dim=0))  # (T, Ndet, Ndet)

    # Nominal twin starting at zero misregistration and mu_tau = 1.0 frames
    wfs_twin = PyramidWFS(wfs_params, device).eval()
    dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()

    # Spy on MakeZonalModes to verify <= K = 2 calls per outer optimizer step
    call_count = {"n": 0}
    orig_mzm = dm_twin.MakeZonalModes

    def _counted_mzm(*args, **kwargs):
        call_count["n"] += 1
        return orig_mzm(*args, **kwargs)

    monkeypatch.setattr(dm_twin, "MakeZonalModes", _counted_mzm)

    cal = DynamicTwinCalibrator(wfs_twin, dm_twin, device)
    n_iter = 160
    res = cal.fit_stream_variational(
        commands,
        frames,
        num_epochs=2,
        active_params=("rotationAngle", "shiftX"),
        tau_min=tau_min,
        tau_max=tau_max,
        init_mu_tau=1.0,
        init_alpha=0.70,
        init_sigma_z=0.35,
        init_tau_rise=0.3,
        chunk_size=32,
        n_iter=n_iter,
        lr_dm=5e-3,
        lr_temporal=5e-2,
        kl_weight=1.0,
        rw_weight=1e-4,
        seed=0,
    )

    # At most K = 2 calls per outer optimizer step
    assert call_count["n"] <= 2 * n_iter, (
        f"MakeZonalModes called {call_count['n']} times for K=2, n_iter={n_iter}"
    )
    assert res.data_losses[-1] < res.data_losses[0]

    fitted_rot = res.schedule.get_epoch_values("rotationAngle").detach().cpu()
    fitted_sx = res.schedule.get_epoch_values("shiftX").detach().cpu()
    fitted_tau_rise = float(res.tau_rise.mean().item())

    # Spec tolerances: rot within 0.4 deg, mu_tau within 0.15, alpha within 0.20, sigma_tau > 0.10
    assert abs(float(fitted_rot[0]) - true_rotations[0]) < 0.4, f"rot0={fitted_rot[0]:.3f}"
    assert abs(float(fitted_rot[1]) - true_rotations[1]) < 0.4, f"rot1={fitted_rot[1]:.3f}"
    assert abs(float(fitted_sx.mean()) - true_shift_x) < 0.01 * wfs_params["D"], f"sx={fitted_sx}"
    assert abs(fitted_tau_rise - true_tau_rise) < 0.15, f"tau_rise={fitted_tau_rise:.3f}"
    assert abs(res.mu_tau - true_mu_tau) < 0.15, f"mu_tau={res.mu_tau:.3f} vs {true_mu_tau}"
    assert abs(res.alpha - true_alpha) < 0.20, f"alpha={res.alpha:.3f} vs {true_alpha}"
    assert res.sigma_tau > 0.10, f"sigma_tau collapsed: {res.sigma_tau:.4f}"


def test_variational_calibrated_poisson_ron_and_rolling_shutter(
    tiny_wfs_params, tiny_dm_params, device
):
    """Calibrated Poisson + RON ELBO and rolling-shutter Path A calibration run
    cleanly with finite parameters and decreasing data loss."""
    torch.manual_seed(19)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=12,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
        shutterMode="rolling_dual_half",
        rollingShutterSkew=0.35,
        subexposureNodes=3,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=6, signedAmplitude=1e-5)

    wfs_true = PyramidWFS(wfs_params, device).eval()
    wfs_true.Nphotons = 5e4
    wfs_true.RON = 2.0
    dm_true = DeformableMirror(
        wfs_params,
        dm_params,
        device,
        misreg=dict(
            rotationAngle=2.5,
            shiftX=0.0,
            shiftY=0.0,
            anamorphosisAngle=0.0,
            radialScaling=0.0,
            tangentialScaling=0.0,
        ),
    ).eval()
    total_act = int(dm_true.totalAct.item())
    M2C = dm_true.MakeZernikeM2C(6)

    T = 40
    with torch.no_grad():
        commands = (0.5 * torch.randn(T, 6, device=device)) @ M2C.T
        bin_edges = wfs_true.subexposure_bin_edges()
        eng_true = MarkovZOHActuatorEngine(total_act=total_act, tau_rise=0.5, device=device)
        a_sub = eng_true.subexposure_bin_means(
            commands.unsqueeze(0), delay=1.3, bin_edges=bin_edges
        ).squeeze(0)  # (T, Q, totalAct)
        opd_nodes = torch.einsum("tqc,chw->qthw", a_sub, dm_true.IF)
        wfs_true.useNoise = True
        frames_noisy = wfs_true.forward_subexposures(opd_nodes, bin_edges=bin_edges)

    wfs_twin = PyramidWFS(wfs_params, device).eval()
    wfs_twin.Nphotons = 5e4
    wfs_twin.RON = 2.0
    dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()
    cal = DynamicTwinCalibrator(wfs_twin, dm_twin, device)

    res = cal.fit_stream_variational(
        commands,
        frames_noisy,
        num_epochs=1,
        active_params=("rotationAngle",),
        tau_min=0.5,
        tau_max=3.5,
        init_mu_tau=1.0,
        init_tau_rise=0.2,
        n_photons=5e4,
        ron=2.0,
        chunk_size=16,
        n_iter=60,
        lr_dm=2e-2,
        lr_temporal=5e-2,
        kl_weight=1.0,
        seed=3,
    )
    assert math.isfinite(res.losses[-1])
    assert res.data_losses[-1] < res.data_losses[0]
    fitted_rot = float(res.schedule.get_epoch_values("rotationAngle")[0].item())
    assert abs(fitted_rot - 2.5) < 0.8, f"fitted_rot={fitted_rot:.3f}"


# ---------------------------------------------------------------------------
# Path B: expected_lag_kernel, cancel_probe_pol, rebuild_reconstruction_matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("loop_step_offset", [0, 1])
def test_probe_expected_lag_kernel_double_precision_gradcheck(device, loop_step_offset):
    """Double-precision gradcheck on 9-node Gauss-Hermite continuous ZOH
    expected_lag_kernel (global and rolling-shutter row_lags) and exact parity
    against MarkovZOHActuatorEngine impulse response."""
    f64_device = torch.device("cpu") if device.type == "mps" else device
    mu_z = torch.tensor(-0.35, device=f64_device, dtype=torch.float64, requires_grad=True)
    sigma_z = torch.tensor(0.28, device=f64_device, dtype=torch.float64, requires_grad=True)
    tau_rise = torch.tensor(0.55, device=f64_device, dtype=torch.float64, requires_grad=True)

    def fn_global(mz, sz, tr):
        return expected_lag_kernel(
            mz, sz, tr, tau_min=0.5, tau_max=4.0, L_max=5, d_exp=0.9, loop_step_offset=loop_step_offset
        )

    assert torch.autograd.gradcheck(fn_global, (mu_z, sigma_z, tau_rise), eps=1e-6, atol=1e-5, rtol=1e-4)

    row_lags = torch.linspace(0.0, 0.4, 6, device=f64_device, dtype=torch.float64, requires_grad=True)

    def fn_rolling(mz, sz, tr, rl):
        return expected_lag_kernel(
            mz,
            sz,
            tr,
            tau_min=0.5,
            tau_max=4.0,
            L_max=5,
            d_exp=1.0,
            loop_step_offset=loop_step_offset,
            row_lags=rl,
        )

    out_roll = fn_rolling(mu_z, sigma_z, tau_rise, row_lags)
    assert out_roll.shape == (6, 6, 1)
    assert torch.autograd.gradcheck(
        fn_rolling, (mu_z, sigma_z, tau_rise, row_lags), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # Verify delay_moments_from_latent gradcheck with non-zero tau_min
    def mom_fn(mz, sz):
        mt, st = delay_moments_from_latent(mz, sz, tau_max=4.0, tau_min=0.5)
        return torch.stack((mt, st))

    assert torch.autograd.gradcheck(mom_fn, (mu_z, sigma_z), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Exact parity against MarkovZOHActuatorEngine unit impulse response (sigma_z -> 0)
    if loop_step_offset == 0:
        tau_val = 1.37
        tr_val = 0.65
        d_exp_val = 0.85
        p_val = (tau_val - 0.5) / (4.0 - 0.5)
        mz_det = torch.tensor(math.log(p_val / (1.0 - p_val)), device=f64_device, dtype=torch.float64)
        sz_det = torch.tensor(0.0, device=f64_device, dtype=torch.float64)
        lags_t = torch.tensor([0.0, 0.25, 0.45], device=f64_device, dtype=torch.float64)
        k_analytic = expected_lag_kernel(
            mz_det, sz_det, tr_val, tau_min=0.5, tau_max=4.0, L_max=6, d_exp=d_exp_val, row_lags=lags_t
        ).squeeze(-1)  # (7, 3)

        eng = MarkovZOHActuatorEngine(
            total_act=1, tau_rise=tr_val, d_exp=d_exp_val, device=f64_device, dtype=torch.float64
        )
        u_imp = torch.zeros((1, 7, 1), device=f64_device, dtype=torch.float64)
        u_imp[0, 0, 0] = 1.0
        a_imp = eng.unroll(
            u_imp, delay=tau_val, lag_offsets=lags_t
        ).a_exp_mean.squeeze(0).squeeze(-1)  # (7, 3)
        torch.testing.assert_close(k_analytic, a_imp, atol=1e-12, rtol=1e-12)

        # 2nd-order underdamped resonance + Prony creep parity & float64 gradcheck
        w0_val, z_val = 2.4, 0.45
        ca_val, ct_val = [0.1], [6.0]
        k_2nd = expected_lag_kernel(
            mz_det,
            sz_det,
            tau_min=0.5,
            tau_max=4.0,
            L_max=6,
            d_exp=d_exp_val,
            row_lags=lags_t,
            omega_0=w0_val,
            zeta=z_val,
            creep_alphas=ca_val,
            creep_taus=ct_val,
        ).squeeze(-1)  # (7, 3)
        eng_2nd = MarkovZOHActuatorEngine(
            total_act=1,
            order=2,
            omega_0=w0_val,
            zeta=z_val,
            n_creep=1,
            creep_alphas=ca_val,
            creep_taus=ct_val,
            d_exp=d_exp_val,
            device=f64_device,
            dtype=torch.float64,
        )
        a_imp_2nd = eng_2nd.unroll(
            u_imp, delay=tau_val, lag_offsets=lags_t
        ).a_exp_mean.squeeze(0).squeeze(-1)  # (7, 3)
        torch.testing.assert_close(k_2nd, a_imp_2nd, atol=1e-12, rtol=1e-12)

        w0_t = torch.tensor(w0_val, device=f64_device, dtype=torch.float64, requires_grad=True)
        z_t = torch.tensor(z_val, device=f64_device, dtype=torch.float64, requires_grad=True)
        ca_t = torch.tensor(ca_val, device=f64_device, dtype=torch.float64, requires_grad=True)
        ct_t = torch.tensor(ct_val, device=f64_device, dtype=torch.float64, requires_grad=True)

        def fn_2nd(mz, sz, w0, ze, ca, ct):
            return expected_lag_kernel(
                mz,
                sz,
                tau_min=0.5,
                tau_max=4.0,
                L_max=5,
                d_exp=d_exp_val,
                omega_0=w0,
                zeta=ze,
                creep_alphas=ca,
                creep_taus=ct,
            )

        assert torch.autograd.gradcheck(
            fn_2nd, (mu_z, sigma_z, w0_t, z_t, ca_t, ct_t), eps=1e-6, atol=1e-5, rtol=1e-4
        )


def test_probe_rebuild_reconstruction_matrix_double_precision_gradcheck(
    tiny_wfs_params, tiny_dm_params, device
):
    """Double-precision gradcheck on rebuild_reconstruction_matrix(..., enable_grad=True)."""
    wfs_params = dict(
        tiny_wfs_params(modulation=2.0),
        Nres=8,
        sampling=2.0,
        centralObstruction=0.25,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=4)
    f64_device = torch.device("cpu") if device.type == "mps" else device
    wfs = PyramidWFS(wfs_params, f64_device).double().eval()
    dm = DeformableMirror(wfs_params, dm_params, f64_device).double().eval()
    M2C = dm.MakeZernikeM2C(4)
    cal = DynamicTwinCalibrator(wfs, dm, f64_device)

    weights = torch.randn(wfs.Ndet * wfs.Ndet, 4, device=f64_device, dtype=torch.float64)
    rot0 = dm._rotationAngle.detach().clone().requires_grad_(True)
    mech0 = dm._mechCoupling.detach().clone().requires_grad_(True)

    def fn(rot, mech):
        dm._parameters["_rotationAngle"] = rot
        dm._parameters["_mechCoupling"] = mech
        R = cal.rebuild_reconstruction_matrix(M2C, enable_grad=True)
        return (R * weights).sum() * 1e-4

    assert torch.autograd.gradcheck(fn, (rot0, mech0), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_cancel_probe_pol_suppresses_closed_loop_rebound(
    tiny_wfs_params, tiny_dm_params, device
):
    """Active POL probe cancellation (cancel_probe_pol) removes the twin-predicted
    probe WFS signature across 2-D frames, flattened signals, and rolling-shutter
    row states, sharply reducing closed-loop probe rebound in G_z."""
    torch.manual_seed(77)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=12,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=4, signedAmplitude=1e-5)

    wfs = PyramidWFS(wfs_params, device).eval()
    dm = DeformableMirror(wfs_params, dm_params, device).eval()
    n_modes = 4
    M2C = dm.MakeZernikeM2C(n_modes)
    with torch.no_grad():
        wfs.BuildReferenceIntensity()
        wfs.BuildReconstructionMatrix(dm(M2C.T))
        D_probe = wfs.iMat.reshape(n_modes, wfs.Ndet, wfs.Ndet).clone()

    # Shape & linear cancellation verification (2-D, flattened, and row-resolved)
    with torch.no_grad():
        a_p = 0.02 * torch.randn(3, n_modes, device=device)
        base_frame = wfs(torch.zeros(3, wfs.Nres, wfs.Nres, device=device))
        probed_frame = wfs(-dm(a_p @ M2C.T))
        cleaned_2d = cancel_probe_pol(probed_frame, a_p, D_probe, command_sign=-1.0)
        assert (cleaned_2d - base_frame).abs().max() < 0.1 * (probed_frame - base_frame).abs().max()

        cleaned_1d = cancel_probe_pol(
            probed_frame.flatten(start_dim=1),
            a_p,
            D_probe.flatten(start_dim=1),
            command_sign=-1.0,
        )
        torch.testing.assert_close(cleaned_1d, cleaned_2d.flatten(start_dim=1), atol=1e-7, rtol=1e-6)

        a_row = a_p.unsqueeze(1).expand(3, wfs.Ndet, n_modes)
        cleaned_row = cancel_probe_pol(probed_frame, a_row, D_probe, command_sign=-1.0)
        torch.testing.assert_close(cleaned_row, cleaned_2d, atol=1e-7, rtol=1e-6)

    # Closed-loop rebound suppression check
    def _run_rebound(use_cancel: bool) -> float:
        torch.manual_seed(5)
        B, T = 4, 80
        probe_std = 0.06
        eng_total = MarkovZOHActuatorEngine(total_act=int(dm.totalAct.item()), tau_rise=0.4, device=device)
        eng_probe = MarkovZOHActuatorEngine(total_act=n_modes, tau_rise=0.4, device=device)
        acc = ProbeLagAccumulator(
            L_max=4,
            n_probes=n_modes,
            n_modes=n_modes,
            frame_shape=(wfs.Ndet, wfs.Ndet),
            probe_std=probe_std,
            device=device,
        )
        z_ctrl = torch.zeros(B, n_modes, device=device)
        a_tot = torch.zeros(B, int(dm.totalAct.item()), device=device)
        a_prb = torch.zeros(B, n_modes, device=device)
        with torch.no_grad():
            for _ in range(T):
                frames_raw = wfs(-dm(a_tot))
                frames_ctrl = (
                    cancel_probe_pol(frames_raw, a_prb, D_probe, command_sign=-1.0)
                    if use_cancel
                    else frames_raw
                )
                z_ctrl = 0.99 * z_ctrl + 0.35 * wfs.GetReconstructedOPD(frames_ctrl)
                probe = probe_std * torch.randn(B, n_modes, device=device)
                acc.update(frames_raw, probe, modal_commands=z_ctrl)
                a_tot = eng_total.step((z_ctrl + probe) @ M2C.T, delay=1.2).a_exp_mean
                a_prb = eng_probe.step(probe, delay=1.2).a_exp_mean
        G_z = acc.estimate_modal_covariance()
        return float(G_z.pow(2).sum().sqrt().item())

    rebound_raw = _run_rebound(use_cancel=False)
    rebound_pol = _run_rebound(use_cancel=True)
    assert rebound_raw > 0.2
    assert rebound_pol < 0.05 * rebound_raw, (
        f"POL cancellation rebound {rebound_pol:.4f} not << raw rebound {rebound_raw:.4f}"
    )


# ---------------------------------------------------------------------------
# Path B: Closed-loop turbulent SVD-IV + dual-half rolling shutter (Task 4.4)
# ---------------------------------------------------------------------------

def test_probe_lag_demodulation_svd_iv_under_turbulence_and_rolling_shutter(
    tiny_wfs_params, tiny_dm_params, device
):
    """Spec scenario: 8-mode closed-loop turbulent rollout (Modulation=3.0 lambda/D,
    gain=0.35) with nProbes=4 < nModes white modal probes, physical DM
    rotationAngle=8.0 deg, tau_rise=0.7 frames, mu_tau=1.4 frames, and
    rolling_dual_half skew Delta_tau_roll=0.4 frames (L_max=5).
    Verifies:
      - ProbeLagAccumulator records H(ell) and G_z(d),
      - SVD-reduced IV eliminates closed-loop integrator rebound bias (beating
        naive open-loop G_z=None),
      - recovered rotationAngle within atol=0.5 deg,
      - mu_tau within atol=0.15 frames,
      - tau_rise within atol=0.20 frames,
      - LagDemodFitResult reports distinct sigma_z_marginal and sigma_z_innov."""
    torch.manual_seed(2026)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
        shutterMode="rolling_dual_half",
        rollingShutterSkew=0.4,
        subexposureNodes=5,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=8, signedAmplitude=1e-5)

    true_rot = 8.0
    true_tau_rise = 0.7
    true_mu_tau = 1.4
    misreg_true = dict(
        rotationAngle=true_rot,
        shiftX=0.0,
        shiftY=0.0,
        anamorphosisAngle=0.0,
        radialScaling=0.0,
        tangentialScaling=0.0,
    )

    wfs = PyramidWFS(wfs_params, device).eval()
    dm_phys = DeformableMirror(wfs_params, dm_params, device, misreg=misreg_true).eval()
    dm_twin_iv = DeformableMirror(wfs_params, dm_params, device).eval()
    dm_twin_naive = DeformableMirror(wfs_params, dm_params, device).eval()

    n_modes = 8
    n_probes = 4  # Strictly fewer probes than controlled modes (4 < 8)
    M2C = dm_twin_iv.MakeZernikeM2C(n_modes)  # (totalAct, 8)
    # Probe 4 non-trivial modes (e.g., 2, 3, 4, 5 — oblique/vertical astigmatism & trefoil/coma
    # plus tip/tilt) that rotate cleanly into the unprobed partner modes under 8 deg DM rotation
    probe_indices = [0, 2, 4, 6]
    P_modes = M2C[:, probe_indices].contiguous()  # (totalAct, 4)

    with torch.no_grad():
        wfs.BuildReferenceIntensity()
        wfs.BuildReconstructionMatrix(dm_twin_iv(M2C.T))

    B = 12
    T = 280
    probe_std = 0.08
    gain = 0.35
    leak = 0.99
    Q = wfs.subexposure_nodes
    bin_edges = wfs.subexposure_bin_edges()

    acc = ProbeLagAccumulator(
        L_max=5,
        n_probes=n_probes,
        n_modes=n_modes,
        frame_shape=(wfs.Ndet, wfs.Ndet),
        probe_std=probe_std,
        command_sign=-1.0,
        device=device,
    )
    eng = MarkovZOHActuatorEngine(
        total_act=int(dm_phys.totalAct.item()), tau_rise=true_tau_rise, device=device
    )

    g_cpu = torch.Generator(device="cpu").manual_seed(2026)
    with torch.no_grad():
        atmos_z = (0.30 * torch.randn(B, n_modes, generator=g_cpu)).to(device)
        z_ctrl = torch.zeros(B, n_modes, device=device)
        opd_dm_nodes = torch.zeros(Q, B, wfs.Nres, wfs.Nres, device=device)

        for _ in range(T):
            atmos_z = 0.96 * atmos_z + (0.08 * torch.randn(B, n_modes, generator=g_cpu)).to(device)
            opd_atmos = dm_twin_iv(atmos_z @ M2C.T)  # (B, Nres, Nres)
            residual_nodes = opd_atmos.unsqueeze(0) - opd_dm_nodes  # (Q, B, Nres, Nres)

            frames = wfs.forward_subexposures(residual_nodes, bin_edges=bin_edges)
            z_rec = wfs.GetReconstructedOPD(frames)
            z_ctrl = leak * z_ctrl + gain * z_rec

            probe = (probe_std * torch.randn(B, n_probes, generator=g_cpu)).to(device)
            acc.update(frames, probe, modal_commands=z_ctrl)

            total_cmd = z_ctrl @ M2C.T + probe @ P_modes.T  # (B, totalAct)
            a_bins = eng.subexposure_bin_means(
                total_cmd, delay=true_mu_tau, bin_edges=bin_edges
            )  # (B, Q, totalAct)
            opd_dm_nodes = torch.einsum("bqc,chw->qbhw", a_bins, dm_phys.IF)

    H_obs, G_z = acc.estimate(return_G_z=True)
    assert H_obs.shape == (6, n_probes, wfs.Ndet, wfs.Ndet)
    assert G_z is not None and G_z.shape == (6, n_modes, n_probes)
    # Closed-loop integrator rebound is genuinely present in G_z
    assert float(G_z[1:].abs().max().item()) > 0.05

    # Full-modal SVD-reduced closed-loop IV fit
    cal_iv = DynamicTwinCalibrator(wfs, dm_twin_iv, device)
    res_iv = cal_iv.fit_lag_demodulated(
        H_obs,
        P_modes,
        G_z=G_z,
        M2C=M2C,
        active_params=("rotationAngle",),
        tau_min=0.5,
        tau_max=3.5,
        init_mu_tau=1.0,
        init_tau_rise=0.3,
        loop_step_offset=1,
        fit_tau_rise=True,
        fit_optical_gain=True,
        assumed_alpha=0.80,
        n_iter=150,
        lr_dm=1.5e-2,
        lr_temporal=5e-2,
        lr_gain=5e-2,
        apply_to_dm=True,
    )

    fitted_rot = dm_twin_iv.GetMisreg()[0]["rotationAngle"]
    assert res_iv.kernel.shape == (6, wfs.Ndet, 1)
    assert abs(fitted_rot - true_rot) < 0.5, f"fitted_rot={fitted_rot:.3f} vs {true_rot}"
    assert abs(res_iv.mu_tau - true_mu_tau) < 0.15, f"mu_tau={res_iv.mu_tau:.3f} vs {true_mu_tau}"
    assert abs(res_iv.tau_rise - true_tau_rise) < 0.20, (
        f"tau_rise={res_iv.tau_rise:.3f} vs {true_tau_rise}"
    )

    # Distinct sigma_z_marginal and sigma_z_innov fields
    expected_innov = res_iv.sigma_z_marginal * math.sqrt(1.0 - res_iv.assumed_alpha**2)
    assert res_iv.sigma_z_innov == pytest.approx(expected_innov, rel=1e-6)
    assert res_iv.sigma_z == pytest.approx(res_iv.sigma_z_innov, rel=1e-6)
    assert res_iv.sigma_z_innov < res_iv.sigma_z_marginal

    # Naive open-loop fit (ignoring G_z) suffers rebound bias -> higher fit error / worse parameter error
    cal_naive = DynamicTwinCalibrator(wfs, dm_twin_naive, device)
    res_naive = cal_naive.fit_lag_demodulated(
        H_obs,
        P_modes,
        G_z=None,
        active_params=("rotationAngle",),
        tau_min=0.5,
        tau_max=3.5,
        init_mu_tau=1.0,
        init_tau_rise=0.3,
        loop_step_offset=1,
        fit_tau_rise=True,
        fit_optical_gain=True,
        n_iter=150,
        lr_dm=1.5e-2,
        lr_temporal=5e-2,
        lr_gain=5e-2,
        apply_to_dm=True,
    )
    # Naive open-loop fit (ignoring G_z) suffers severe closed-loop rebound bias
    fitted_rot_naive = dm_twin_naive.GetMisreg()[0]["rotationAngle"]
    assert abs(fitted_rot - true_rot) < 0.25 * abs(fitted_rot_naive - true_rot), (
        f"IV rotation error ({abs(fitted_rot - true_rot):.3f} deg) did not strongly beat "
        f"naive open-loop error ({abs(fitted_rot_naive - true_rot):.3f} deg)"
    )
    assert abs(res_iv.tau_rise - true_tau_rise) < abs(res_naive.tau_rise - true_tau_rise), (
        f"IV tau_rise error ({abs(res_iv.tau_rise - true_tau_rise):.3f}) did not beat "
        f"naive open-loop error ({abs(res_naive.tau_rise - true_tau_rise):.3f})"
    )


# ---------------------------------------------------------------------------
# Path B: Online R(t) refresh vs frozen R_0 under multi-epoch DM drift
# ---------------------------------------------------------------------------

def test_online_reconstructor_refresh_outperforms_frozen_under_dm_drift(
    tiny_wfs_params, tiny_dm_params, device
):
    """Multi-epoch closed-loop rollout with MarkovZOHActuatorEngine where the
    physical DM drifts to rotationAngle = 8.0 deg and mechCoupling +0.10:
    periodic step_online (with G_z IV) + R_k refresh achieves strictly lower
    steady-state residual nm RMS over wfs.pupil than frozen initial R_0."""
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    init_mech = 0.30
    dm_params = dict(
        tiny_dm_params,
        Nactuator=5,
        Nmodes=6,
        signedAmplitude=1e-5,
        MechCoupling=init_mech,
    )

    n_modes = 8
    B = 8
    probe_steps = 120
    eval_steps = 40
    steps_per_epoch = probe_steps + eval_steps
    n_epochs = 3
    total_steps = steps_per_epoch * n_epochs
    rot_schedule = [2.0, 5.0, 8.0]
    mech_schedule = [init_mech + 0.03, init_mech + 0.07, init_mech + 0.10]

    torch.manual_seed(99)
    base_dm = DeformableMirror(wfs_params, dm_params, device).eval()
    M2C = base_dm.MakeZernikeM2C(n_modes)
    probe_std = 0.08
    with torch.no_grad():
        atmos_seq = []
        az = 0.35 * torch.randn(B, n_modes, device=device)
        for _ in range(total_steps):
            az = 0.97 * az + 0.08 * torch.randn(B, n_modes, device=device)
            atmos_seq.append(base_dm(az @ M2C.T))
        probe_seq = probe_std * torch.randn(total_steps, B, n_modes, device=device)

    def run_rollout(refresh_online: bool):
        wfs_loop = PyramidWFS(wfs_params, device).eval()
        dm_phys = DeformableMirror(wfs_params, dm_params, device).eval()
        dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()

        cal = DynamicTwinCalibrator(wfs_loop, dm_twin, device)
        cal.rebuild_reconstruction_matrix(M2C, enable_grad=False)
        acc = ProbeLagAccumulator(
            L_max=4,
            n_probes=n_modes,
            n_modes=n_modes,
            frame_shape=(wfs_loop.Ndet, wfs_loop.Ndet),
            probe_std=probe_std,
            command_sign=-1.0,
            device=device,
        )
        eng = MarkovZOHActuatorEngine(
            total_act=int(dm_phys.totalAct.item()), tau_rise=0.4, device=device
        )
        pupil_mask = wfs_loop.pupil.bool()

        z_ctrl = torch.zeros(B, n_modes, device=device)
        opd_dm = torch.zeros(B, wfs_loop.Nres, wfs_loop.Nres, device=device)
        rms_nm_history = []

        for epoch in range(n_epochs):
            with torch.no_grad():
                dm_phys.rotationAngle = torch.tensor([rot_schedule[epoch]], device=device)
                dm_phys.mechCoupling = torch.tensor([mech_schedule[epoch]], device=device)
                dm_phys.MakeZonalModes()

            for local_t in range(steps_per_epoch):
                t = epoch * steps_per_epoch + local_t
                with torch.no_grad():
                    residual = atmos_seq[t] - opd_dm
                    res_p = residual[:, pupil_mask]
                    res_p = res_p - res_p.mean(dim=-1, keepdim=True)
                    rms_nm = float(res_p.pow(2).mean().sqrt().item() * 1e9)
                    rms_nm_history.append(rms_nm)

                    frames = wfs_loop(residual)
                    z_rec = wfs_loop.GetReconstructedOPD(frames)
                    z_ctrl = 0.99 * z_ctrl + 0.35 * z_rec

                    p_t = probe_seq[t] if local_t < probe_steps else torch.zeros_like(probe_seq[t])
                    if local_t < probe_steps:
                        acc.update(frames, p_t, modal_commands=z_ctrl)

                    a_eff = eng.step((z_ctrl + p_t) @ M2C.T, delay=0.9).a_exp_mean
                    opd_dm = dm_phys(a_eff)

                if refresh_online and local_t == probe_steps - 1:
                    cal.step_online(
                        acc,
                        M2C,
                        M2C,
                        active_params=("rotationAngle", "mechCoupling"),
                        tau_min=0.2,
                        tau_max=2.5,
                        init_mu_tau=0.9,
                        init_tau_rise=0.3,
                        loop_step_offset=1,
                        fit_tau_rise=True,
                        fit_optical_gain=True,
                        n_iter=80,
                        lr_dm=1.5e-2,
                        lr_temporal=5e-2,
                        lr_gain=5e-2,
                        rw_weight=1e-4,
                        reset_accumulator=True,
                    )

        final_tail = rms_nm_history[-eval_steps:]
        return sum(final_tail) / len(final_tail), dm_twin.GetMisreg()

    rms_frozen, _ = run_rollout(refresh_online=False)
    rms_online, (misreg_fit, dmdict_fit) = run_rollout(refresh_online=True)

    assert rms_online < rms_frozen, (
        f"Online R_k refresh ({rms_online:.2f} nm) did not beat frozen R_0 ({rms_frozen:.2f} nm); "
        f"fitted rot={misreg_fit['rotationAngle']:.2f} deg, mech={dmdict_fit['MechCoupling']:.3f}"
    )


def test_online_temporal_pol_refresh_beats_frozen_and_static_under_dm_drift(
    tiny_wfs_params, tiny_dm_params, device
):
    """Spec scenario: multi-epoch closed-loop turbulent rollout (delay=1.6 frames,
    tau_rise=0.6 frames) across which physical DM rotationAngle drifts to 8.0 deg
    and mechCoupling shifts by +0.10. Periodic step_online TemporalPOLReconstructor
    refresh achieves strictly lower steady-state residual nm RMS than BOTH frozen
    R_0 AND static spatial-only R_k refresh on identical seeds."""
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    init_mech = 0.30
    dm_params = dict(
        tiny_dm_params,
        Nactuator=5,
        Nmodes=6,
        signedAmplitude=1e-5,
        MechCoupling=init_mech,
    )

    n_modes = 6
    B = 6
    probe_steps = 110
    eval_steps = 50
    steps_per_epoch = probe_steps + eval_steps
    n_epochs = 2
    total_steps = steps_per_epoch * n_epochs
    rot_schedule = [4.0, 8.0]
    mech_schedule = [init_mech + 0.05, init_mech + 0.10]
    delay_true = 1.6
    tau_rise_true = 0.6
    omega_vib = 2.0 * math.pi * 45.0 / 1000.0

    torch.manual_seed(131)
    base_dm = DeformableMirror(wfs_params, dm_params, device).eval()
    M2C = base_dm.MakeZernikeM2C(n_modes)
    probe_std = 0.06
    with torch.no_grad():
        A_wind = torch.eye(n_modes, device=device) * 0.96
        for k in range(0, n_modes - 1, 2):
            A_wind[k, k + 1] = 0.10
            A_wind[k + 1, k] = -0.10
        atmos_z_seq = []
        az = 0.20 * torch.randn(B, n_modes, device=device)
        t_grid = torch.arange(total_steps, device=device, dtype=torch.float32)
        phase0 = 2.0 * math.pi * torch.rand(B, 1, device=device)
        vib = 0.25 * torch.sin(omega_vib * t_grid.unsqueeze(0) + phase0)
        for t in range(total_steps):
            az = az @ A_wind.T + 0.05 * torch.randn(B, n_modes, device=device)
            zt = az.clone()
            zt[:, 0] = zt[:, 0] + vib[:, t]
            atmos_z_seq.append(zt)
        atmos_z_all = torch.stack(atmos_z_seq, dim=0)  # (total_steps, B, n_modes)
        atmos_opd_seq = [base_dm(atmos_z_all[t] @ M2C.T) for t in range(total_steps)]
        probe_seq = probe_std * torch.randn(total_steps, B, n_modes, device=device)

    def _run_mode(mode: str):
        # mode in {"frozen", "static_online", "temporal_online"}
        wfs_loop = PyramidWFS(wfs_params, device).eval()
        dm_phys = DeformableMirror(wfs_params, dm_params, device).eval()
        dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()
        cal = DynamicTwinCalibrator(wfs_loop, dm_twin, device)
        cal.rebuild_reconstruction_matrix(M2C, enable_grad=False)

        acc = ProbeLagAccumulator(
            L_max=5,
            n_probes=n_modes,
            n_modes=n_modes,
            frame_shape=(wfs_loop.Ndet, wfs_loop.Ndet),
            probe_std=probe_std,
            command_sign=-1.0,
            device=device,
        )
        eng_phys = MarkovZOHActuatorEngine(
            total_act=int(dm_phys.totalAct.item()), tau_rise=tau_rise_true, device=device
        )
        eng_shadow = MarkovZOHActuatorEngine(
            total_act=n_modes, tau_rise=tau_rise_true, device=device
        )
        pupil_mask = wfs_loop.pupil.bool()

        temporal_rec = None
        z_ctrl = torch.zeros(B, n_modes, device=device)
        a_shadow_prev = torch.zeros(B, n_modes, device=device)
        opd_dm = torch.zeros(B, wfs_loop.Nres, wfs_loop.Nres, device=device)
        pol_buf: list[torch.Tensor] = []
        rms_nm_history = []

        for epoch in range(n_epochs):
            with torch.no_grad():
                dm_phys.rotationAngle = torch.tensor([rot_schedule[epoch]], device=device)
                dm_phys.mechCoupling = torch.tensor([mech_schedule[epoch]], device=device)
                dm_phys.MakeZonalModes()

            for local_t in range(steps_per_epoch):
                t = epoch * steps_per_epoch + local_t
                with torch.no_grad():
                    residual = atmos_opd_seq[t] - opd_dm
                    res_p = residual[:, pupil_mask]
                    res_p = res_p - res_p.mean(dim=-1, keepdim=True)
                    rms_nm_history.append(float(res_p.pow(2).mean().sqrt().item() * 1e9))

                    frames = wfs_loop(residual)
                    z_rec = wfs_loop.GetReconstructedOPD(frames)
                    pol_buf.append((z_rec + a_shadow_prev).detach())

                    if mode == "temporal_online" and temporal_rec is not None:
                        z_ctrl = temporal_rec(frames)
                    else:
                        z_ctrl = 0.99 * z_ctrl + 0.30 * z_rec

                    p_t = probe_seq[t] if local_t < probe_steps else torch.zeros_like(probe_seq[t])
                    if local_t < probe_steps:
                        acc.update(frames, p_t, modal_commands=z_ctrl)

                    u_tot_modal = z_ctrl + p_t
                    a_eff = eng_phys.step(u_tot_modal @ M2C.T, delay=delay_true).a_exp_mean
                    a_shadow_prev = eng_shadow.step(u_tot_modal, delay=delay_true).a_exp_mean
                    opd_dm = dm_phys(a_eff)

                if mode in ("static_online", "temporal_online") and local_t == probe_steps - 1:
                    pol_hist = torch.stack(pol_buf[-probe_steps:], dim=0)
                    res_step = cal.step_online(
                        acc,
                        M2C,
                        M2C,
                        active_params=("rotationAngle", "mechCoupling"),
                        tau_min=0.5,
                        tau_max=3.5,
                        init_mu_tau=1.5,
                        init_tau_rise=0.5,
                        loop_step_offset=1,
                        fit_tau_rise=True,
                        fit_optical_gain=True,
                        n_iter=70,
                        lr_dm=1.5e-2,
                        lr_temporal=5e-2,
                        lr_gain=5e-2,
                        rw_weight=1e-4,
                        reset_accumulator=True,
                        reconstructor=temporal_rec,
                        build_temporal_reconstructor=(mode == "temporal_online"),
                        pol_history=pol_hist if mode == "temporal_online" else None,
                        gamma_sg=0.80,
                        g_range=(0.8, 1.2),
                        tau_rise_range=(0.3, 0.9),
                        delta_tau=0.2,
                        stage1_iters=70,
                        wind_rank=4,
                        n_vib=1,
                    )
                    if mode == "temporal_online":
                        temporal_rec = res_step.temporal_reconstructor
                        temporal_rec.reset(batch_size=B)

        tail = rms_nm_history[-eval_steps:]
        return sum(tail) / len(tail)

    rms_frozen = _run_mode("frozen")
    rms_static = _run_mode("static_online")
    rms_temporal = _run_mode("temporal_online")

    assert rms_static < rms_frozen, (
        f"Static online R_k ({rms_static:.2f} nm) did not beat frozen R_0 ({rms_frozen:.2f} nm)"
    )
    assert rms_temporal < rms_static, (
        f"TemporalPOLReconstructor step_online ({rms_temporal:.2f} nm) did not beat "
        f"static R_k ({rms_static:.2f} nm) and frozen R_0 ({rms_frozen:.2f} nm)"
    )


# ---------------------------------------------------------------------------
# MPS float32 compatibility guard
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_dynamic_twin_calibrator_mps_float32_compatibility(tiny_wfs_params, tiny_dm_params):
    """Path A and Path B calibration run natively on Apple Silicon MPS in float32
    with zero on-device float64 allocations."""
    mps = torch.device("mps")
    torch.manual_seed(13)

    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=8,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
        shutterMode="rolling_dual_half",
        rollingShutterSkew=0.3,
        subexposureNodes=3,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=4, signedAmplitude=1e-5)

    wfs = PyramidWFS(wfs_params, mps).eval()
    dm = DeformableMirror(wfs_params, dm_params, mps).eval()
    M2C = dm.MakeZernikeM2C(4)

    # expected_lag_kernel on MPS stays float32
    k_mps = expected_lag_kernel(
        torch.tensor(-0.2, device=mps, dtype=torch.float32),
        torch.tensor(0.2, device=mps, dtype=torch.float32),
        torch.tensor(0.5, device=mps, dtype=torch.float32),
        tau_min=0.5,
        tau_max=3.5,
        L_max=4,
        row_lags=wfs.row_skew_lags(),
    )
    assert k_mps.device.type == "mps" and k_mps.dtype == torch.float32

    # Path A short run on MPS
    T = 16
    with torch.no_grad():
        cmds = (0.4 * torch.randn(T, 4, device=mps)) @ M2C.T
        bin_edges = wfs.subexposure_bin_edges()
        eng = MarkovZOHActuatorEngine(total_act=int(dm.totalAct.item()), tau_rise=0.4, device=mps)
        a_sub = eng.subexposure_bin_means(cmds.unsqueeze(0), delay=1.2, bin_edges=bin_edges).squeeze(0)
        frms = wfs.forward_subexposures(torch.einsum("tqc,chw->qthw", a_sub, dm.IF), bin_edges=bin_edges)

    cal = DynamicTwinCalibrator(wfs, dm, mps)
    res_a = cal.fit_stream_variational(
        cmds,
        frms,
        num_epochs=2,
        active_params=("rotationAngle",),
        chunk_size=8,
        n_iter=4,
        seed=0,
    )
    assert res_a.m.device.type == "mps" and res_a.m.dtype == torch.float32
    assert res_a.tau_rise.dtype == torch.float32

    # Path B short run on MPS (with G_z + SVD + cancel_probe_pol)
    acc = ProbeLagAccumulator(
        L_max=3, n_probes=2, n_modes=4, frame_shape=(wfs.Ndet, wfs.Ndet), probe_std=0.1, device=mps
    )
    with torch.no_grad():
        for t in range(10):
            acc.update(
                frms[t : t + 1],
                0.1 * torch.randn(1, 2, device=mps),
                modal_commands=0.1 * torch.randn(1, 4, device=mps),
            )
    H_obs, G_z = acc.estimate(return_G_z=True)
    assert H_obs.device.type == "mps" and H_obs.dtype == torch.float32
    assert G_z.device.type == "mps" and G_z.dtype == torch.float32

    D_p = torch.randn(2, wfs.Ndet, wfs.Ndet, device=mps)
    clean_mps = cancel_probe_pol(frms[:2], torch.randn(2, 2, device=mps), D_p)
    assert clean_mps.device.type == "mps" and clean_mps.dtype == torch.float32

    res_b = cal.fit_lag_demodulated(
        H_obs,
        M2C[:, :2],
        G_z=G_z,
        M2C=M2C,
        active_params=("rotationAngle",),
        n_iter=4,
        apply_to_dm=False,
    )
    assert res_b.kernel.device.type == "mps" and res_b.kernel.dtype == torch.float32
    assert res_b.optical_gains.device.type == "mps" and res_b.optical_gains.dtype == torch.float32
