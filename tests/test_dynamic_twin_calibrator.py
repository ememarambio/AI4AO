"""Tests for AI4AO.DynamicTwinCalibrator (Path A variational calibration &
Path B lag-resolved probe demodulation / online reconstructor refresh)."""
import math

import pytest
import torch

from AI4AO import (
    DMEpochSchedule,
    DMSettlingFilter,
    DeformableMirror,
    DifferentiableDelayLine,
    DynamicTwinCalibrator,
    MeanRevertingDelay,
    ProbeLagAccumulator,
    PyramidWFS,
    expected_lag_kernel,
)
from AI4AO.DynamicTwinCalibrator import delay_moments_from_latent


def _solve_latent_for_target_moments(target_mu_tau, target_sigma_tau, tau_max, alpha):
    """Find (mu_z, sigma_z_innov) such that stationary tau = tau_max * sigmoid(z)
    has E[tau] ~= target_mu_tau and Std(tau) ~= target_sigma_tau."""
    p = target_mu_tau / tau_max
    mu_z = math.log(p / (1.0 - p))
    # First-order Jacobian d(tau)/dz = tau_max * p * (1 - p)
    stat_std = target_sigma_tau / (tau_max * p * (1.0 - p))
    sigma_z = stat_std * math.sqrt(1.0 - alpha**2)
    return mu_z, sigma_z


# ---------------------------------------------------------------------------
# Path A: Variational stream calibration (Task 3.1)
# ---------------------------------------------------------------------------

def test_variational_stream_recovers_drifting_dm_and_stochastic_delay(
    tiny_wfs_params, tiny_dm_params, device
):
    """Synthetic turbulence-free stream (T=120, K=2 epochs):
    DM rotation drifts 0.0 -> 3.0 deg, shiftX = 0.04 * D m, beta = 0.7,
    AR(1) delay mu_tau = 1.6 frames, sigma_tau = 0.25 frames.
    Starting from nominal zero misregistration and mu_tau = 1.0 frames,
    fit_stream_variational recovers rotations within 0.5 deg, mu_tau within
    0.2 frames, and keeps sigma_tau > 0.05 frames."""
    torch.manual_seed(7)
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

    # Ground-truth K=2 epoch schedule: rotation 0.0 -> 3.0 deg, shiftX = 0.04 * D m
    true_shift_x = 0.04 * wfs_params["D"]
    true_rotations = [0.0, 3.0]
    true_beta = 0.7
    true_mu_tau = 1.6
    true_sigma_tau = 0.25
    true_alpha = 0.75
    tau_max = 4.0

    true_sched = DMEpochSchedule(
        dm_true, num_epochs=2, active_params=("rotationAngle", "shiftX")
    )
    true_sched.set_epoch_values("rotationAngle", true_rotations)
    true_sched.set_epoch_values("shiftX", [true_shift_x, true_shift_x])

    mu_z_true, sigma_z_true = _solve_latent_for_target_moments(
        true_mu_tau, true_sigma_tau, tau_max, true_alpha
    )
    true_mrd = MeanRevertingDelay(
        tau_max=tau_max, mu_z=mu_z_true, alpha=true_alpha, sigma_z=sigma_z_true, device=device
    )

    T = 120
    with torch.no_grad():
        # Draw stationary AR(1) delay trajectory (verify empirical moments are close to target)
        tau_seq = true_mrd.sample_trajectory(T, batch_size=1).squeeze(0)  # (T,)
        # Smoothly varied rich modal commands (amplitude ~ 0.6 rad RMS)
        modal_cmds = 0.6 * torch.randn(T, 8, device=device)
        commands = modal_cmds @ M2C.T  # (T, totalAct)

        dline = DifferentiableDelayLine(D_max=6)
        sfilt = DMSettlingFilter(total_act=total_act, beta=true_beta, device=device)
        IF_0 = true_sched.build_epoch_if(0)
        IF_1 = true_sched.build_epoch_if(1)

        opds = []
        for t in range(T):
            u_t = dline.step(commands[t : t + 1], tau_seq[t])
            a_t = sfilt.step(u_t)
            IF_k = IF_0 if t < T // 2 else IF_1
            opds.append(true_sched.forward_epoch(0 if t < T // 2 else 1, a_t, IF_k=IF_k))
        opd_stream = torch.cat(opds, dim=0)  # (T, Nres, Nres)
        frames = wfs_true(opd_stream)  # (T, Ndet, Ndet)

    # Nominal twin starting at zero misregistration and mu_tau = 1.0 frames
    wfs_twin = PyramidWFS(wfs_params, device).eval()
    dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()
    cal = DynamicTwinCalibrator(wfs_twin, dm_twin, device)

    res = cal.fit_stream_variational(
        commands,
        frames,
        num_epochs=2,
        active_params=("rotationAngle", "shiftX"),
        D_max=6,
        tau_max=tau_max,
        init_mu_tau=1.0,
        init_alpha=0.7,
        init_sigma_z=0.35,
        init_beta=0.9,
        chunk_size=30,
        n_iter=140,
        lr_dm=1.5e-2,
        lr_temporal=6e-2,
        kl_weight=2e-3,
        rw_weight=1e-4,
        seed=0,
    )

    assert res.losses[-1] < 0.25 * res.losses[0]

    fitted_rot = res.schedule.get_epoch_values("rotationAngle").detach().cpu()
    fitted_sx = res.schedule.get_epoch_values("shiftX").detach().cpu()
    fitted_beta = float(res.beta.mean().item())

    # Spec tolerances: rotations within 0.5 deg, mu_tau within 0.2 frames, sigma_tau > 0.05 frames
    assert abs(float(fitted_rot[0]) - true_rotations[0]) < 0.5, f"rot0={fitted_rot[0]:.3f}"
    assert abs(float(fitted_rot[1]) - true_rotations[1]) < 0.5, f"rot1={fitted_rot[1]:.3f}"
    # Empirical trajectory mean is the realized target for this 120-frame stream
    assert abs(res.mu_tau - true_mu_tau) < 0.2, f"mu_tau={res.mu_tau:.3f}"
    assert res.sigma_tau > 0.05, f"sigma_tau collapsed: {res.sigma_tau:.4f}"

    # shiftX and beta move accurately toward truth
    assert abs(float(fitted_sx.mean()) - true_shift_x) < 0.015 * wfs_params["D"], f"sx={fitted_sx}"
    assert abs(fitted_beta - true_beta) < 0.15, f"beta={fitted_beta:.3f}"


# ---------------------------------------------------------------------------
# Path B: Expected lag kernel & rebuild_reconstruction_matrix gradcheck (Task 3.2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("loop_step_offset", [0, 1])
def test_probe_expected_lag_kernel_double_precision_gradcheck(device, loop_step_offset):
    """Double-precision gradcheck on 9-node Gauss-Hermite expected_lag_kernel."""
    mu_z = torch.tensor(-0.35, device=device, dtype=torch.float64, requires_grad=True)
    sigma_z = torch.tensor(0.28, device=device, dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(0.65, device=device, dtype=torch.float64, requires_grad=True)

    def fn(mz, sz, b):
        return expected_lag_kernel(
            mz, sz, b, tau_max=4.0, L_max=5, loop_step_offset=loop_step_offset
        )

    assert torch.autograd.gradcheck(fn, (mu_z, sigma_z, beta), eps=1e-6, atol=1e-4, rtol=1e-3)

    # Also verify delay_moments_from_latent gradcheck
    def mom_fn(mz, sz):
        mt, st = delay_moments_from_latent(mz, sz, tau_max=4.0)
        return torch.stack((mt, st))

    assert torch.autograd.gradcheck(mom_fn, (mu_z, sigma_z), eps=1e-6, atol=1e-4, rtol=1e-3)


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
    wfs = PyramidWFS(wfs_params, device).double().eval()
    dm = DeformableMirror(wfs_params, dm_params, device).double().eval()
    M2C = dm.MakeZernikeM2C(4)
    cal = DynamicTwinCalibrator(wfs, dm, device)

    weights = torch.randn(wfs.Ndet * wfs.Ndet, 4, device=device, dtype=torch.float64)
    rot0 = dm._rotationAngle.detach().clone().requires_grad_(True)
    mech0 = dm._mechCoupling.detach().clone().requires_grad_(True)

    def fn(rot, mech):
        dm._parameters["_rotationAngle"] = rot
        dm._parameters["_mechCoupling"] = mech
        R = cal.rebuild_reconstruction_matrix(M2C, enable_grad=True)
        return (R * weights).sum() * 1e-4

    assert torch.autograd.gradcheck(fn, (rot0, mech0), eps=1e-6, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# Path B: Closed-loop turbulent lag demodulation (Task 3.2)
# ---------------------------------------------------------------------------

def test_probe_lag_demodulation_recovers_lag_and_dm_under_turbulence(
    tiny_wfs_params, tiny_dm_params, device
):
    """Closed-loop turbulent rollout (Modulation = 3.0 lambda/D) with zero-mean
    modal probes, injected rotationAngle = 4.0 deg, and fractional lag
    mu_tau = 1.4 frames -> ProbeLagAccumulator + fit_lag_demodulated recovers
    rotationAngle within 0.6 deg and mu_tau within 0.2 frames."""
    torch.manual_seed(123)
    wfs_params = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=16,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.2,
        useNoise=False,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5, Nmodes=6, signedAmplitude=1e-5)

    true_rot = 4.0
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
    dm_twin = DeformableMirror(wfs_params, dm_params, device).eval()

    n_modes = 6
    M2C = dm_twin.MakeZernikeM2C(n_modes)
    with torch.no_grad():
        wfs.BuildReferenceIntensity()
        wfs.BuildReconstructionMatrix(dm_twin(M2C.T))

    # Batched closed-loop turbulent rollout (B=8 parallel streams, T=220 steps)
    # with AR(1) atmospheric modal turbulence + white zero-mean dither probes
    B = 8
    T = 220
    probe_std = 0.08
    gain = 0.3
    leak = 0.99

    acc = ProbeLagAccumulator(
        L_max=4,
        n_probes=n_modes,
        frame_shape=(wfs.Ndet, wfs.Ndet),
        probe_std=probe_std,
        command_sign=-1.0,
        device=device,
    )
    dline = DifferentiableDelayLine(D_max=6)

    with torch.no_grad():
        # Atmospheric modes evolving smoothly via AR(1) (~0.35 rad RMS turbulence)
        atmos_z = 0.35 * torch.randn(B, n_modes, device=device)
        z_ctrl = torch.zeros(B, n_modes, device=device)
        opd_dm = torch.zeros(B, wfs.Nres, wfs.Nres, device=device)

        for _ in range(T):
            atmos_z = 0.96 * atmos_z + 0.10 * torch.randn(B, n_modes, device=device)
            opd_atmos = dm_twin(atmos_z @ M2C.T)
            residual = opd_atmos - opd_dm

            frames = wfs(residual)
            z_rec = wfs.GetReconstructedOPD(frames)
            z_ctrl = leak * z_ctrl + gain * z_rec

            probe = probe_std * torch.randn(B, n_modes, device=device)
            acc.update(frames, probe)

            total_cmd = (z_ctrl + probe) @ M2C.T
            delayed_cmd = dline.step(total_cmd, tau=true_mu_tau)
            opd_dm = dm_phys(delayed_cmd)

    H_obs = acc.estimate()
    assert H_obs.shape == (5, n_modes, wfs.Ndet, wfs.Ndet)

    cal = DynamicTwinCalibrator(wfs, dm_twin, device)
    res = cal.fit_lag_demodulated(
        H_obs,
        M2C,
        active_params=("rotationAngle",),
        tau_max=3.0,
        loop_step_offset=1,
        fit_settling=False,
        fit_optical_gain=True,
        n_iter=120,
        lr_dm=1e-2,
        lr_temporal=5e-2,
        lr_gain=5e-2,
        apply_to_dm=True,
    )

    fitted_rot = dm_twin.GetMisreg()[0]["rotationAngle"]
    assert abs(fitted_rot - true_rot) < 0.6, f"fitted_rot={fitted_rot:.3f} vs {true_rot}"
    assert abs(res.mu_tau - true_mu_tau) < 0.2, f"fitted mu_tau={res.mu_tau:.3f} vs {true_mu_tau}"


# ---------------------------------------------------------------------------
# Path B: Online R(t) refresh vs frozen R_0 under multi-epoch DM drift (Task 3.2)
# ---------------------------------------------------------------------------

def test_online_reconstructor_refresh_outperforms_frozen_under_dm_drift(
    tiny_wfs_params, tiny_dm_params, device
):
    """Multi-epoch closed-loop rollout where the physical DM drifts to
    rotationAngle = 8.0 deg and mechCoupling +0.10: periodic step_online +
    R_k refresh achieves strictly lower steady-state residual nm RMS over
    wfs.pupil than an identical seeded rollout with frozen initial R_0."""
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
    # Drift schedule across the 3 epochs -> reaches 8.0 deg and +0.10 mechCoupling
    rot_schedule = [2.0, 5.0, 8.0]
    mech_schedule = [init_mech + 0.03, init_mech + 0.07, init_mech + 0.10]

    # Pre-generate identical turbulence & probe streams for apples-to-apples comparison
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
            L_max=3,
            n_probes=n_modes,
            frame_shape=(wfs_loop.Ndet, wfs_loop.Ndet),
            probe_std=probe_std,
            command_sign=-1.0,
            device=device,
        )
        dline = DifferentiableDelayLine(D_max=5)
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
                    z_ctrl = 0.99 * z_ctrl + 0.4 * z_rec

                    # Apply probes during demodulation window; measure clean steady-state afterward
                    p_t = probe_seq[t] if local_t < probe_steps else torch.zeros_like(probe_seq[t])
                    if local_t < probe_steps:
                        acc.update(frames, p_t)

                    delayed = dline.step((z_ctrl + p_t) @ M2C.T, tau=0.8)
                    opd_dm = dm_phys(delayed)

                # Refresh R_k once probes for this epoch are collected
                if refresh_online and local_t == probe_steps - 1:
                    cal.step_online(
                        acc,
                        M2C,
                        M2C,
                        active_params=("rotationAngle", "mechCoupling"),
                        tau_max=2.0,
                        loop_step_offset=1,
                        fit_settling=False,
                        fit_optical_gain=True,
                        n_iter=80,
                        lr_dm=1.5e-2,
                        lr_temporal=5e-2,
                        lr_gain=5e-2,
                        rw_weight=1e-4,
                        reset_accumulator=True,
                    )

        # Steady-state residual nm RMS over the probe-free final evaluation window
        final_tail = rms_nm_history[-eval_steps:]
        return sum(final_tail) / len(final_tail), dm_twin.GetMisreg()

    rms_frozen, _ = run_rollout(refresh_online=False)
    rms_online, (misreg_fit, dmdict_fit) = run_rollout(refresh_online=True)

    assert rms_online < rms_frozen, (
        f"Online R_k refresh ({rms_online:.2f} nm) did not beat frozen R_0 ({rms_frozen:.2f} nm); "
        f"fitted rot={misreg_fit['rotationAngle']:.2f} deg, mech={dmdict_fit['MechCoupling']:.3f}"
    )
