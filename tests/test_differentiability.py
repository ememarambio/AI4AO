"""Differentiability is a first-class, non-negotiable constraint anywhere in
the OPD -> WFS/mask -> DM -> loss chain per CLAUDE.md. These tests check
gradient flow explicitly, distinct from "does it run" coverage elsewhere."""
import pytest
import torch
import torch.nn as nn

from AI4AO.FramePreprocess import FramePreprocess
from AI4AO.LossFunctions import RMSELoss
from AI4AO.ZernikeWFS import ZernikeWFS


def test_gradient_flows_through_pyramid_wfs(pyramid_wfs, device):
    # Physically sane OPD magnitude (~tens of nm) rather than O(1) radians,
    # since the WFS now expects meters and converts to phase internally.
    opd = (1e-7 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    frame = pyramid_wfs(opd)
    # Each frame is flux-normalized to sum to 1 (see TorchPropagator.Propagator),
    # so frame.sum() is an OPD-independent constant with an identically-zero
    # gradient -- not a useful differentiability probe. A WFS actually encodes
    # OPD as how flux is spatially *redistributed*, so use the per-sample
    # spatial variance instead, which is sensitive to that redistribution.
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))


def test_gradient_flows_through_zernike_wfs(zernike_wfs, device):
    opd = (1e-7 * torch.randn(2, zernike_wfs.Nres, zernike_wfs.Nres, device=device)).requires_grad_()

    frame = zernike_wfs(opd)
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))


def test_gradient_flows_through_opd_to_phase_conversion(pyramid_wfs, device):
    """Exercises the new WFS-internal OPD->phase conversion (opd * wavenumber)
    as its own gradient-flow path, distinct from the end-to-end WFS checks above.
    wavenumber is always a 4-D (1, Nwavelength, 1, 1) tensor (never a bare
    Python number), so the expected gradient is built by broadcasting rather
    than torch.full_like -- when opd's own wavelength axis is a broadcast
    singleton (as here), the gradient at each position is the *sum* over
    wavenumber's wavelength axis, not a single shared constant."""
    opd = (1e-7 * torch.randn(2, 1, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    phase = pyramid_wfs.wavenumber * opd
    phase.sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    expected = pyramid_wfs.wavenumber.sum(dim=1, keepdim=True).expand_as(opd.grad)
    assert torch.allclose(opd.grad, expected)


def test_gradient_flows_through_multi_wavelength_propagation(pyramid_wfs, device):
    """Exercises gradient flow through the new batched-wavelength path: a
    wavelength tensor with requires_grad=True must still produce finite
    gradients through wfs(opd), since self.wavenumber = 2*pi/wavelength feeds
    directly into the phase computed inside Propagator."""
    wavelength = torch.tensor([635e-9, 750e-9], device=device).requires_grad_()
    pyramid_wfs.wavelength = wavelength

    opd = (1e-7 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    frame = pyramid_wfs(opd)
    assert frame.shape == (2, pyramid_wfs.Npix, pyramid_wfs.Npix)

    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert wavelength.grad is not None
    assert torch.isfinite(wavelength.grad).all()


def test_gradient_flows_through_deformable_mirror_to_coefs_and_misreg(deformable_mirror, device):
    deformable_mirror.train()
    total_act = int(deformable_mirror.totalAct.item())
    coefs = torch.randn(2, total_act, device=device, requires_grad=True)

    shape = deformable_mirror(coefs)
    shape.sum().backward()

    assert coefs.grad is not None
    assert torch.isfinite(coefs.grad).all()

    for name in ["_rotationAngle", "_sign", "_moffatParameter", "_mechCoupling"]:
        param = getattr(deformable_mirror, name)
        assert param.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(param.grad).all()


def test_gradient_flows_end_to_end_opd_to_reconstructor_loss(
    pyramid_wfs, deformable_mirror, tiny_preprocess_params, device
):
    frame_preprocessor = FramePreprocess(tiny_preprocess_params(), pyramid_wfs, device)
    pyramid_wfs.BuildReferenceIntensity()
    frame_preprocessor.ProcessReference(pyramid_wfs.reference_intensity)

    total_act = int(deformable_mirror.totalAct.item())
    Nphases = 2
    opd = (1e-7 * torch.randn(Nphases, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    wfs_frame = pyramid_wfs(opd)
    preprocessed = frame_preprocessor.ProcessFrame(wfs_frame, add_pupil_noise=False)

    reconstructor = nn.Linear(preprocessed[0].numel(), total_act).to(device)
    z_output = reconstructor(preprocessed.flatten(start_dim=1))
    opd_reconstructed = deformable_mirror(z_output)  # mirrors the Trainer.train chain

    loss_fn = RMSELoss()
    Ze = torch.zeros_like(z_output)
    loss = loss_fn(Ze, z_output, pyramid_wfs.pupil, opd, opd_reconstructed, wfs_frame)
    loss.backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))
    assert reconstructor.weight.grad is not None
    assert torch.isfinite(reconstructor.weight.grad).all()


def test_gradient_flows_through_backbone_fields(tiny_wfs_params, device):
    """A loss on an intermediate plane (keep_fields) reaches the OPD, the
    pyramid's mask parameters (through u_P2) and a learnable P0 mask."""
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(modulation=1.0), device, keep_fields=True)
    apodizer = torch.full((wfs.Nres, wfs.Nres), 0.9, device=device, requires_grad=True)
    wfs.SetPlaneMask("P0", transmission=apodizer)
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()

    wfs(opd)
    (torch.abs(wfs.u_P2) ** 2).var(dim=(-2, -1)).sum().backward()

    for grad in (opd.grad, wfs.mainSlope.grad, wfs.maskShifts.grad, apodizer.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)

    opd.grad = None
    wfs(opd)
    (torch.abs(wfs.u_F1) ** 2).amax(dim=(-2, -1)).sum().backward()
    assert opd.grad is not None and torch.any(opd.grad != 0)


def test_gradient_flows_through_zernike_mtf_fields(tiny_zernike_wfs_params, device):
    """MFT hops: a loss on u_F1 reaches the OPD, one on u_P2 reaches the dot depths."""
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=True), device, keep_fields=True)
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()
    wfs(opd)
    ((torch.abs(wfs.u_F1) ** 2).amax(dim=(-2, -1)).sum() + (torch.abs(wfs.u_P2) ** 2).var(dim=(-2, -1)).sum()).backward()
    for grad in (opd.grad, wfs.depths.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


def test_gradient_flows_through_the_mft_camera_and_its_fields(tiny_wfs_params, device):
    """The MFT camera (FocalPlaneWFS default) on the F3 path: losses on the
    frame and on u_F1 / u_P2 / u_F3 reach the OPD and the learnable masks of
    every plane; .eval() freezes the masks and .train() restores them."""
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    from AI4AO.Utils import MakePupil

    camera = FocalPlaneWFS(tiny_wfs_params(), device, learnable_masks=True, focal_window=3, focal_sampling=4,
                           keep_fields=True)
    Nres, n = camera.Nres, camera.focal_window_pix
    camera.SetPlaneMask("P0", phase=0.1 * torch.randn(Nres, Nres, device=device),
                        transmission=torch.full((Nres, Nres), 0.9, device=device))
    camera.SetFocalMask(MakePupil(n, device).float(), amp=-0.5)
    camera.SetPlaneMask("P2", transmission=torch.full((Nres, Nres), 0.9, device=device))
    masks = [camera.mask_P0_phase, camera.mask_P0_logit, camera.mask_F1_profile, camera.mask_P2_logit]

    for loss_of in (lambda frame: frame.amax(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_F3) ** 2).amax(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_P2) ** 2).var(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_F1) ** 2).amax(dim=(-2, -1)).sum()):
        camera.zero_grad()
        opd = (1e-7 * torch.randn(2, Nres, Nres, device=device)).requires_grad_()
        loss_of(camera(opd)).backward()
        assert opd.grad is not None and torch.isfinite(opd.grad).all() and torch.any(opd.grad != 0)
        assert camera.mask_P0_phase.grad is not None and torch.any(camera.mask_P0_phase.grad != 0)

    camera.zero_grad()
    camera(1e-7 * torch.randn(2, Nres, Nres, device=device)).amax(dim=(-2, -1)).sum().backward()
    for mask in masks:
        assert mask.grad is not None and torch.isfinite(mask.grad).all() and torch.any(mask.grad != 0)

    camera.eval()
    assert not any(mask.requires_grad for mask in masks)
    camera.train()
    assert all(mask.requires_grad for mask in masks)


def test_gradient_flows_to_companion_parameters_through_a_pupil_plane_sensor(tiny_wfs_params, device):
    """A pyramid seeing a companion: a loss on the normalized frame and on u_P2
    reaches the companion's separation, angle and contrast (tensors, not
    parameters, so .eval() leaves them free) as well as the OPD."""
    from AI4AO import Companion
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.TorchPropagator import ARCSEC_TO_RAD

    wfs = PyramidWFS(tiny_wfs_params(modulation=1.0), device, keep_fields=True).eval()
    lambda_d = 635e-9 / wfs.D / ARCSEC_TO_RAD
    separation = torch.tensor(1.7 * lambda_d, device=device, requires_grad=True)
    angle = torch.tensor(25.0, device=device, requires_grad=True)
    contrast = torch.tensor(0.3, device=device, requires_grad=True)
    wfs.AddCompanions([Companion(separation, angle, contrast)])
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()
    weights = torch.rand(wfs.Npix, wfs.Npix, device=device)
    ((wfs(opd) * weights).sum() + (torch.abs(wfs.u_P2) ** 2 * weights).sum()).backward()
    for grad in (opd.grad, separation.grad, angle.grad, contrast.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


def test_gradient_flows_to_the_coronagraph_masks(tiny_wfs_params, device):
    """Losses on the coronagraphic image and on the fields u_P2 / u_F3 reach the
    apodizer coefficients, the dot diameter (fixed window, tanh edge), the Lyot
    stop's ratio and obstruction, and the OPD. .eval() freezes them all."""
    from AI4AO import Coronagraph, DotOcculter

    c = Coronagraph(tiny_wfs_params(), device, occulter=DotOcculter(3.0), lyot_ratio=0.85, apodizer_order=2,
                    keep_fields=True)
    masks = [c.apodizer_theta, c.occulter.diameter, c.lyot_ratio, c.lyot_obstruction]
    for loss_of in (lambda image: image.sum(),
                    lambda image: (torch.abs(c.u_F3) ** 2).sum(),
                    lambda image: (torch.abs(c.u_P2) ** 2 * torch.rand_like(c.u_P2.real)).sum()):
        c.zero_grad()
        opd = (1e-7 * torch.randn(2, c.Nres, c.Nres, device=device)).requires_grad_()
        loss_of(c(opd)).backward()
        assert opd.grad is not None and torch.isfinite(opd.grad).all() and torch.any(opd.grad != 0)
        assert c.apodizer_theta.grad is not None and torch.any(c.apodizer_theta.grad != 0)
        assert c.occulter.diameter.grad is not None and torch.any(c.occulter.diameter.grad != 0)
    c.zero_grad()
    c(1e-7 * torch.randn(2, c.Nres, c.Nres, device=device)).sum().backward()
    for mask in masks:
        assert mask.grad is not None and torch.isfinite(mask.grad).all() and torch.any(mask.grad != 0)
    c.eval()
    assert not any(mask.requires_grad for mask in masks)


# ---------------------------------------------------------------------------
# Learned optics in a loop that uses the reference (RepoReview 2026-12-01 GRAD-13)
# ---------------------------------------------------------------------------

def _sensors(tiny_wfs_params, tiny_zernike_wfs_params, device):
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.ZernikeWFS import ZernikeWFS
    return {"pyramid": PyramidWFS(tiny_wfs_params(), device),
            "zernike_fft": ZernikeWFS(tiny_zernike_wfs_params(), device),
            "zernike_mtf": ZernikeWFS(tiny_zernike_wfs_params(use_mtf=True), device)}


@pytest.mark.parametrize("name", ["pyramid", "zernike_fft", "zernike_mtf"])
def test_learned_mask_loop_with_the_reference_runs_several_steps(tiny_wfs_params, tiny_zernike_wfs_params,
                                                                 device, name):
    """Each train-mode forward rebuilds the reference on its own graph, so a loss on
    frame - reference can backpropagate step after step (it failed at step 1 when the
    reference kept the graph of train())."""
    wfs = _sensors(tiny_wfs_params, tiny_zernike_wfs_params, device)[name].train()
    wfs.useNoise = False
    params = [p for p in wfs.parameters() if p.requires_grad]
    assert params
    optimizer = torch.optim.Adam(params, lr=1e-3)
    for _ in range(3):
        opd = 5e-8 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
        optimizer.zero_grad()
        loss = (wfs(opd) - wfs.reference_intensity).pow(2).sum()
        loss.backward()
        optimizer.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_eval_reference_has_no_graph(pyramid_wfs):
    pyramid_wfs.eval()
    assert not pyramid_wfs.reference_intensity.requires_grad


def test_masked_annular_half_occluded_pupil_finite_gradients_and_gradcheck(
    tiny_wfs_params, tiny_dm_params, device
):
    """Double-precision DM -> PyramidWFS chain on an annular (centralObstruction=0.3)
    + half-occluded pupil yields finite gradients everywhere and passes gradcheck."""
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.PyramidWFS import PyramidWFS

    wfs_params = dict(tiny_wfs_params(modulation=1.0), Nres=8, sampling=2.0, centralObstruction=0.3, useNoise=False)
    dm_params = dict(tiny_dm_params, Nactuator=5)

    f64_device = torch.device("cpu") if device.type == "mps" else device
    wfs = PyramidWFS(wfs_params, f64_device).double().train()
    dm = DeformableMirror(wfs_params, dm_params, f64_device).double().train()

    # Annular + half-occluded pupil mask
    half_pupil = wfs.pupil.clone()
    half_pupil[:, wfs.Nres // 2:] = False
    assert half_pupil.any() and not half_pupil.all()

    total_act = int(dm.totalAct.item())
    coefs = (0.01 * torch.randn(1, total_act, device=f64_device, dtype=torch.float64)).requires_grad_(True)
    weights = torch.randn(1, wfs.Npix, wfs.Npix, device=f64_device, dtype=torch.float64)

    opd = dm(coefs)
    opd.retain_grad()
    frame = wfs(opd, pupil=half_pupil.unsqueeze(0))
    assert frame.dtype == torch.float64
    ((frame * weights).sum()).backward()

    assert coefs.grad is not None and torch.isfinite(coefs.grad).all()
    assert opd.grad is not None and torch.isfinite(opd.grad).all()
    for name, p in dm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"DM {name} non-finite grad"
    for name, p in wfs.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"WFS {name} non-finite grad"

    # Double-precision gradcheck through DM -> PyramidWFS on the masked pupil
    wfs.eval()
    dm.train()
    c0 = (0.01 * torch.randn(1, total_act, device=f64_device, dtype=torch.float64)).requires_grad_(True)
    rot0 = dm._rotationAngle.detach().clone().requires_grad_(True)
    mech0 = dm._mechCoupling.detach().clone().requires_grad_(True)

    def fn(c, rot, mech):
        dm._parameters["_rotationAngle"] = rot
        dm._parameters["_mechCoupling"] = mech
        frame_out = wfs(dm(c), pupil=half_pupil.unsqueeze(0))
        return (frame_out * weights).sum()

    assert torch.autograd.gradcheck(fn, (c0, rot0, mech0), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_temporal_optical_chain_masked_pupil_finite_gradients_and_gradcheck(
    tiny_wfs_params, tiny_dm_params, device
):
    """Spec scenario: 3-step unrolled temporal optical chain (DropStaleRTCDelay ->
    MarkovZOHActuatorEngine -> DMEpochSchedule -> rolling-shutter PyramidWFS with Q=2)
    in float64/complex128 on an annular (centralObstruction=0.3) + half-occluded pupil
    yields finite gradients everywhere and passes torch.autograd.gradcheck."""
    if device.type == "mps":
        pytest.skip("MPS does not support float64/complex128")
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.Temporal import DMEpochSchedule, DropStaleRTCDelay, MarkovZOHActuatorEngine

    wfs_params = dict(
        tiny_wfs_params(modulation=1.0),
        Nres=8,
        sampling=2.0,
        centralObstruction=0.3,
        useNoise=False,
        shutterMode="rolling_dual_half",
        rollingShutterSkew=0.4,
        d_exp=1.0,
        subexposureNodes=2,
    )
    dm_params = dict(tiny_dm_params, Nactuator=5)

    wfs = PyramidWFS(wfs_params, device).double().eval()
    dm = DeformableMirror(wfs_params, dm_params, device).double().eval()

    half_pupil = wfs.pupil.clone()
    half_pupil[:, wfs.Nres // 2:] = False
    assert half_pupil.any() and not half_pupil.all()

    total_act = int(dm.totalAct.item())
    torch.manual_seed(0)
    cmds = (0.015 * torch.randn(1, 3, total_act, device=device, dtype=torch.float64)).requires_grad_(True)
    delay_mod = DropStaleRTCDelay(
        tau_min=0.2, tau_max=1.5, mu_z=-0.4, alpha=0.75, sigma_z=0.25, device=device, dtype=torch.float64
    )
    eps_delay = torch.tensor([[0.15, -0.30, 0.20]], device=device, dtype=torch.float64)
    engine = MarkovZOHActuatorEngine(
        total_act=total_act, order=1, tau_rise=0.55, device=device, dtype=torch.float64
    )
    schedule = DMEpochSchedule(
        dm,
        num_epochs=2,
        active_params=("rotationAngle", "mechCoupling", "shiftX"),
    )
    schedule.set_epoch_values("rotationAngle", [0.0, 2.5])
    skew = torch.tensor(0.4, device=device, dtype=torch.float64, requires_grad=True)
    fixed_edges = wfs.subexposure_bin_edges(Q=2, Delta_tau_roll=0.4)
    weights = torch.randn(3, 1, wfs.Npix, wfs.Npix, device=device, dtype=torch.float64)

    # Forward rollout + finite gradient check across all inputs & parameters
    arrivals, preemption = delay_mod.sample_trajectory(3, eps=eps_delay)
    arrivals.retain_grad()
    a_bins = engine.subexposure_bin_means(
        cmds, arrivals, preemption=preemption, bin_edges=fixed_edges
    )  # (1, 3, 2, totalAct)
    IF_epochs = [schedule.build_epoch_if(0), schedule.build_epoch_if(1)]
    frames = []
    for t in range(3):
        epoch_k = 0 if t < 2 else 1
        # Map (Q=2, B=1, totalAct) -> (Q=2, B=1, Nres, Nres)
        a_t_qb = a_bins[:, t].transpose(0, 1)  # (2, 1, totalAct)
        opd_t_qb = schedule.forward_epoch(epoch_k, a_t_qb, IF_k=IF_epochs[epoch_k])
        frames.append(
            wfs.forward_subexposures(
                opd_t_qb, pupil=half_pupil.unsqueeze(0), Delta_tau_roll=skew, bin_edges=fixed_edges
            )
        )
    frames_t = torch.stack(frames, dim=0)
    assert frames_t.dtype == torch.float64

    loss = (frames_t * weights).sum()
    loss.backward()

    for label, grad in [
        ("cmds", cmds.grad),
        ("arrivals", arrivals.grad),
        ("delay.mu_z", delay_mod.mu_z.grad),
        ("raw_tau_rise", engine.raw_tau_rise.grad),
        ("skew", skew.grad),
        ("rotationAngle", schedule.epoch_params["rotationAngle"].grad),
        ("mechCoupling", schedule.epoch_params["mechCoupling"].grad),
        ("shiftX", schedule.epoch_params["shiftX"].grad),
    ]:
        assert grad is not None, f"{label} got no gradient"
        assert torch.isfinite(grad).all(), f"{label} has non-finite gradient"
        assert grad.abs().sum().item() > 0.0, f"{label} got zero gradient"

    # Double-precision gradcheck on the 3-step masked-pupil rolling-shutter optical rollout
    c0 = cmds.detach().clone().requires_grad_(True)
    A0 = arrivals.detach().clone().requires_grad_(True)
    tr0 = engine.raw_tau_rise.detach().clone().requires_grad_(True)
    sk0 = skew.detach().clone().requires_grad_(True)
    rot0 = schedule.epoch_params["rotationAngle"].detach().clone().requires_grad_(True)
    mech0 = schedule.epoch_params["mechCoupling"].detach().clone().requires_grad_(True)
    sx0 = schedule.epoch_params["shiftX"].detach().clone().requires_grad_(True)

    def rollout_fn(c_in, A_in, r_tr_in, sk_in, rot_in, mech_in, sx_in):
        g_in = delay_mod.preemption_weights(A_in)
        tau_in = torch.nn.functional.softplus(r_tr_in)
        ab = engine.subexposure_bin_means(c_in, A_in, preemption=g_in, bin_edges=fixed_edges, tau_rise=tau_in)
        schedule.epoch_params._parameters["rotationAngle"] = rot_in
        schedule.epoch_params._parameters["mechCoupling"] = mech_in
        schedule.epoch_params._parameters["shiftX"] = sx_in

        if0 = schedule.build_epoch_if(0)
        if1 = schedule.build_epoch_if(1)
        out_frames = []
        for t in range(3):
            a_t_qb = ab[:, t].transpose(0, 1)
            opd_t_qb = schedule.forward_epoch(0 if t < 2 else 1, a_t_qb, IF_k=if0 if t < 2 else if1)
            out_frames.append(
                wfs.forward_subexposures(
                    opd_t_qb, pupil=half_pupil.unsqueeze(0), Delta_tau_roll=sk_in, bin_edges=fixed_edges
                )
            )
        return (torch.stack(out_frames, dim=0) * weights).sum()

    assert torch.autograd.gradcheck(
        rollout_fn,
        (c0, A0, tr0, sk0, rot0, mech0, sx0),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("sensor_kind", ["zernike", "focal_plane"])
def test_masked_pupil_rolling_shutter_gradcheck_zernike_and_focal_plane(
    tiny_wfs_params, tiny_zernike_wfs_params, device, sensor_kind
):
    """Masked-pupil (centralObstruction=0.3 + half-occluded) rolling-shutter Q=2
    finite-gradient and float64 gradcheck on ZernikeWFS and FocalPlaneWFS."""
    if device.type == "mps":
        pytest.skip("MPS does not support float64/complex128")
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    from AI4AO.ZernikeWFS import ZernikeWFS

    if sensor_kind == "zernike":
        p = dict(tiny_zernike_wfs_params(use_mtf=False), Nres=8, sampling=2.0, centralObstruction=0.3, useNoise=False)
        sensor = ZernikeWFS(p, device).double().eval()
    else:
        p = dict(tiny_wfs_params(), Nres=8, centralObstruction=0.3, useNoise=False)
        sensor = FocalPlaneWFS(p, device, sampling=2.0, fov=6.0, propagation="mft").double().eval()

    sensor.shutter_mode = "rolling_dual_half"
    sensor.Delta_tau_roll = 0.4
    sensor.Q = 2
    half_pupil = sensor.pupil.clone()
    half_pupil[:, sensor.Nres // 2:] = False

    torch.manual_seed(1)
    opd_um = (0.08 * torch.randn(2, 1, sensor.Nres, sensor.Nres, device=device, dtype=torch.float64)).requires_grad_(True)
    skew = torch.tensor(0.4, device=device, dtype=torch.float64, requires_grad=True)
    edges = sensor.subexposure_bin_edges(Q=2, Delta_tau_roll=0.4)
    with torch.no_grad():
        ref = sensor.forward_subexposures(opd_um.detach() * 1e-6, pupil=half_pupil.unsqueeze(0), Delta_tau_roll=0.4, bin_edges=edges)
    weights = torch.randn_like(ref)

    def fn(x_um, sk):
        fr = sensor.forward_subexposures(x_um * 1e-6, pupil=half_pupil.unsqueeze(0), Delta_tau_roll=sk, bin_edges=edges)
        return (fr * weights).sum()

    assert torch.autograd.gradcheck(fn, (opd_um, skew), eps=1e-6, atol=1e-4, rtol=1e-3)
