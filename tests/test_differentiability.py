"""Differentiability is a first-class, non-negotiable constraint anywhere in
the OPD -> WFS/mask -> DM -> loss chain per CLAUDE.md. These tests check
gradient flow explicitly, distinct from "does it run" coverage elsewhere."""
import torch
import torch.nn as nn

from AI4AO.FramePreprocess import FramePreprocess
from AI4AO.LossFunctions import RMSELoss
from AI4AO.ShackHartmannWFS import ShackHartmannWFS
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


def test_gradient_flows_through_shack_hartmann_wfs_frame(tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=3, n_pix_per_subap=4, n_res=10, central_obstruction=0.3),
        device,
    )
    wavelength = torch.tensor([500e-9, 750e-9], device=device, requires_grad=True)
    wfs.wavelength = wavelength

    half_mask = torch.ones(2, wfs.Nres, wfs.Nres, device=device)
    half_mask[:, :, : wfs.Nres // 2] = 0.0
    opd = (50e-9 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()

    frame = wfs(opd, pupil=half_mask)
    assert frame.shape == (2, wfs.Npix, wfs.Npix)
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))
    assert wavelength.grad is not None
    assert torch.isfinite(wavelength.grad).all()

    # Double-precision autograd gradcheck on the 2D frame propagator
    wfs_f64 = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=2, n_pix_per_subap=4, n_res=8, spot_crosstalk=True),
        device,
    ).double().eval()
    opd_units = (0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: wfs_f64(x * 1e-7),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_gradient_flows_through_shack_hartmann_wfs_slopes(tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=4,
            n_pix_per_subap=6,
            n_res=16,
            central_obstruction=0.3,
            centroidThreshold=5e-4,
            centroidSoftness=50.0,
            centroidWindow=2.0,
        ),
        device,
    )
    wavelength = torch.tensor([500e-9, 750e-9], device=device, requires_grad=True)
    wfs.wavelength = wavelength

    half_mask = torch.ones(2, wfs.Nres, wfs.Nres, device=device)
    half_mask[:, :, : wfs.Nres // 2] = 0.0
    opd = (50e-9 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()

    slopes = wfs.GetSlopes(opd, pupil=half_mask)
    assert slopes.shape == (2, 2, 4, 4)
    assert torch.all(slopes[:, :, :, :2] == 0.0)

    slopes.pow(2).sum().backward()
    assert opd.grad is not None and torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))
    assert wavelength.grad is not None and torch.isfinite(wavelength.grad).all()

    # Double-precision autograd gradcheck on GetSlopes with softplus thresholding
    wfs_f64 = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=2,
            n_pix_per_subap=4,
            n_res=8,
            centroidThreshold=2e-3,
            centroidSoftness=50.0,
            centroidWindow=1.5,
        ),
        device,
    ).double().eval()
    opd_units = (0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: wfs_f64.GetSlopes(x * 1e-7),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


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


def test_gradient_flows_through_polychromatic_get_psf(pyramid_wfs, device):
    """GetPSF's multi-wavelength path resamples via grid_sample using
    coordinates built from wavelength (scale = wavelength[-1]/wavelength), so
    gradients w.r.t. wavelength must still flow through that resampling, not
    just through the plain wavenumber*opd phase conversion."""
    wavelength = torch.tensor([635e-9, 750e-9], device=device).requires_grad_()
    pyramid_wfs.wavelength = wavelength

    opd = (1e-7 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    psf = pyramid_wfs.GetPSF(opd)
    assert psf.shape == (2, pyramid_wfs.Npix, pyramid_wfs.Npix)

    psf.sum().backward()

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
    pyramid_wfs, deformable_mirror, tiny_wfs_params, device
):
    frame_preprocessor = FramePreprocess(tiny_wfs_params(), pyramid_wfs, device)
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


def test_gradient_flows_through_make_spider_pupil_all_geometry_params(device):
    from AI4AO.Utils import MakeSpiderPupil

    # Odd grid with zero shift, zero hub offsets, and zero D_sec exercises exact
    # pixel-center coincidence at the origin and spider hubs without NaNs.
    n_res = 17
    grid_d = 8.0
    tau = 0.5 * (grid_d / n_res)

    D = torch.tensor(7.6, device=device, dtype=torch.float64, requires_grad=True)
    D_sec = torch.tensor(0.0, device=device, dtype=torch.float64, requires_grad=True)
    shift_x = torch.tensor(0.0, device=device, dtype=torch.float64, requires_grad=True)
    shift_y = torch.tensor(0.0, device=device, dtype=torch.float64, requires_grad=True)
    spider_angles = torch.tensor([40.0, 140.0], device=device, dtype=torch.float64, requires_grad=True)
    spider_widths = torch.tensor([0.35, 0.35], device=device, dtype=torch.float64, requires_grad=True)
    spider_offsets = torch.zeros((2, 2), device=device, dtype=torch.float64, requires_grad=True)

    pupil = MakeSpiderPupil(
        n_res,
        device=device,
        D=D,
        D_sec=D_sec,
        shift_x=shift_x,
        shift_y=shift_y,
        spider_angles=spider_angles,
        spider_widths=spider_widths,
        spider_offsets=spider_offsets,
        tau=tau,
        grid_diameter=grid_d,
    )
    weight = torch.linspace(0.5, 2.0, n_res, device=device, dtype=torch.float64)
    loss = (pupil * weight.view(1, -1) * weight.flip(0).view(-1, 1)).sum()
    loss.backward()

    for name, p in [
        ("D", D),
        ("D_sec", D_sec),
        ("shift_x", shift_x),
        ("shift_y", shift_y),
        ("spider_angles", spider_angles),
        ("spider_widths", spider_widths),
        ("spider_offsets", spider_offsets),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name} non-finite"
        assert not torch.allclose(p.grad, torch.zeros_like(p.grad)), f"{name} zero grad"

    # Double-precision gradcheck on odd grid across all 7 geometric parameters
    D2 = torch.tensor(7.6, device=device, dtype=torch.float64, requires_grad=True)
    D_sec2 = torch.tensor(2.4, device=device, dtype=torch.float64, requires_grad=True)
    sx2 = torch.tensor(0.2, device=device, dtype=torch.float64, requires_grad=True)
    sy2 = torch.tensor(-0.15, device=device, dtype=torch.float64, requires_grad=True)
    ang2 = torch.tensor([51.75, 128.25], device=device, dtype=torch.float64, requires_grad=True)
    wid2 = torch.tensor([0.35, 0.35], device=device, dtype=torch.float64, requires_grad=True)
    off2 = torch.tensor([[0.6, 0.0], [-0.6, 0.0]], device=device, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda d, ds, sx, sy, a, w, o: MakeSpiderPupil(
            n_res,
            device=device,
            D=d,
            D_sec=ds,
            shift_x=sx,
            shift_y=sy,
            spider_angles=a,
            spider_widths=w,
            spider_offsets=o,
            tau=tau,
            grid_diameter=grid_d,
        ),
        (D2, D_sec2, sx2, sy2, ang2, wid2, off2),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
