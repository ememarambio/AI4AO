"""Tests for AI4AO.ShackHartmannWFS."""
import numpy as np
import pytest
import torch

import AI4AO
from AI4AO.PhaseDataset import Zernike
from AI4AO.ShackHartmannWFS import SHWFS, ShackHartmannWFS


def _box_centroids(frame, n_subap, n_pix_per_subap):
    """Compute per-subaperture (cx, cy) centroids in pixels relative to box center
    for a (..., N_mla, N_mla) detector frame (helper for Group 1 analytical checks)."""
    lead = frame.shape[:-2]
    P = n_pix_per_subap
    boxes = (
        frame.reshape(*lead, n_subap, P, n_subap, P)
        .movedim(-3, -2)
    )  # (*lead, nSubap, nSubap, P, P)
    coords = torch.arange(P, device=frame.device, dtype=frame.dtype) - (P - 1) / 2.0
    flux = boxes.sum(dim=(-2, -1))
    safe_flux = torch.where(flux > 0, flux, torch.ones_like(flux))
    cx = torch.where(flux > 0, (boxes * coords.view(1, P)).sum(dim=(-2, -1)) / safe_flux, torch.zeros_like(flux))
    cy = torch.where(flux > 0, (boxes * coords.view(P, 1)).sum(dim=(-2, -1)) / safe_flux, torch.zeros_like(flux))
    return cx, cy, boxes


def _linear_x_tilt_opd(batch_size, n_res, d_tel, alpha, device, dtype=torch.float32):
    """Create a pure +x (column-axis) linear tilt OPD of slope `alpha` (m/m)."""
    x = (torch.arange(n_res, device=device, dtype=dtype) - (n_res - 1) / 2.0) / n_res * d_tel
    return (alpha * x).view(1, 1, n_res).expand(batch_size, n_res, n_res).clone()


# ---------------------------------------------------------------------------
# 1.1 Configuration, alias exports, buffers, hybrid scale, non-divisible Nres
# ---------------------------------------------------------------------------

def test_config_and_alias_exports(tiny_sh_wfs_params, device):
    assert SHWFS is ShackHartmannWFS
    assert AI4AO.ShackHartmannWFS is ShackHartmannWFS
    assert AI4AO.SHWFS is ShackHartmannWFS

    wfs = ShackHartmannWFS(tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=6, n_res=16), device)
    assert wfs.Npix == 24
    assert wfs.extract_crop_base == 24
    assert np.array_equal(wfs.pupil_centers, np.array([[12, 12]], dtype=np.int32))
    assert wfs.pupil_centers.dtype == np.int32

    # Buffers must be registered so .double() / .to() move/cast them automatically.
    buffer_names = dict(wfs.named_buffers())
    assert "pupil" in buffer_names
    assert "valid_subaps" in buffer_names
    assert "_wavelength" in buffer_names
    assert "_subap_box_coords" in buffer_names
    assert wfs.valid_subaps.dtype == torch.bool
    assert wfs.valid_subaps.shape == (4, 4)
    assert wfs.nValidSubap == int(wfs.valid_subaps.sum().item()) > 0

    # Explicit validSubaps override
    custom_mask = torch.zeros((4, 4), dtype=torch.bool)
    custom_mask[1:3, 1:3] = True
    wfs_custom = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=6, n_res=16, validSubaps=custom_mask),
        device,
    )
    assert torch.equal(wfs_custom.valid_subaps.cpu(), custom_mask)
    assert wfs_custom.nValidSubap == 4

    # Validation errors on incomplete/invalid scale config
    bad_only_f = tiny_sh_wfs_params()
    bad_only_f.pop("sampling")
    bad_only_f["f_lenslet"] = 0.02
    with pytest.raises(ValueError, match="f_lenslet"):
        ShackHartmannWFS(bad_only_f, device)

    bad_neg_sampling = tiny_sh_wfs_params(sampling=-1.0)
    with pytest.raises(ValueError, match="sampling"):
        ShackHartmannWFS(bad_neg_sampling, device)

    # Guard against absurdly huge N_fft from unit typos (fails fast instead of OOMing)
    bad_tiny_sampling = ShackHartmannWFS(tiny_sh_wfs_params(sampling=1e-3), device)
    with pytest.raises(ValueError, match="N_fft"):
        bad_tiny_sampling(torch.zeros(1, 16, 16, device=device))


def test_config_f_lenslet_pixel_size_matches_sampling(device):
    common = {
        "Nres": 40,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": 10,
        "nPixPerSubap": 8,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    params_phys = dict(common, f_lenslet=20.0, pixelSize=50e-6)
    params_dimless = dict(common, sampling=2.0)

    wfs_phys = ShackHartmannWFS(params_phys, device).eval()
    wfs_dimless = ShackHartmannWFS(params_dimless, device).eval()

    assert np.isclose(wfs_phys.sampling, 2.0, atol=1e-12)

    opd = 50e-9 * torch.randn(2, 40, 40, device=device)
    with torch.no_grad():
        frame_phys = wfs_phys(opd)
        frame_dimless = wfs_dimless(opd)

    assert torch.allclose(frame_phys, frame_dimless, atol=1e-6)
    assert torch.allclose(
        wfs_phys.ExtractSlopes(frame_phys),
        wfs_dimless.ExtractSlopes(frame_dimless),
        atol=1e-6,
    )
    cx_p, cy_p, _ = _box_centroids(frame_phys, 10, 8)
    cx_d, cy_d, _ = _box_centroids(frame_dimless, 10, 8)
    assert torch.allclose(cx_p, cx_d, atol=1e-6)
    assert torch.allclose(cy_p, cy_d, atol=1e-6)


def test_non_divisible_nres_resamples_differentiably(device):
    params = {
        "Nres": 36,
        "D": 1.0,
        "Wavelength": 635e-9,
        "nSubap": 10,
        "nPixPerSubap": 6,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device)
    assert wfs.n_sub_px == 4
    assert wfs.N_eff == 40

    opd = (50e-9 * torch.randn(2, 36, 36, device=device)).requires_grad_()
    frame = wfs(opd)

    assert frame.shape == (2, 60, 60)
    assert torch.all(frame >= 0)
    assert torch.allclose(frame.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)

    torch.var(frame, dim=(-2, -1)).sum().backward()
    assert opd.grad is not None
    assert opd.grad.shape == (2, 36, 36)
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))


# ---------------------------------------------------------------------------
# 1.2 Batched FFT spot propagation, symmetry, polychromatic, crosstalk
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_pix_per_subap", [8, 9])
def test_frame_shape_normalization_and_even_odd_symmetry(n_pix_per_subap, device):
    n_subap = 6
    n_res = 24
    params = {
        "Nres": n_res,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    expected_npix = n_subap * n_pix_per_subap

    # Random OPD batch normalization & non-negativity
    opd_rand = 40e-9 * torch.randn(3, n_res, n_res, device=device)
    with torch.no_grad():
        frame_rand = wfs(opd_rand)
    assert frame_rand.shape == (3, expected_npix, expected_npix)
    assert torch.all(frame_rand >= 0)
    assert torch.allclose(
        frame_rand.sum(dim=(-2, -1)), torch.ones(3, device=device), atol=1e-5
    )

    # Flat wavefront: every subaperture spot is strictly centrosymmetric (yielding
    # 0.0 centroids), and every fully illuminated interior subaperture spot has
    # exact horizontal and vertical reflection symmetry around (M - 1) / 2.
    wfs.BuildReferenceIntensity()
    assert wfs.reference_intensity.shape == (expected_npix, expected_npix)

    with torch.no_grad():
        frame_flat = wfs(torch.zeros(1, n_res, n_res, device=device))
    cx, cy, boxes = _box_centroids(frame_flat, n_subap, n_pix_per_subap)
    assert torch.allclose(boxes, boxes.flip(-1).flip(-2), atol=1e-6)
    assert torch.allclose(cx, torch.zeros_like(cx), atol=1e-6)
    assert torch.allclose(cy, torch.zeros_like(cy), atol=1e-6)

    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    full_interior = sub_illum == 1.0
    assert full_interior.any()
    interior_boxes = boxes[:, full_interior]
    assert torch.allclose(interior_boxes, interior_boxes.flip(-1), atol=1e-6)
    assert torch.allclose(interior_boxes, interior_boxes.flip(-2), atol=1e-6)

    # +x column OPD tilt must shift spots toward +x columns (and not y)
    alpha = (1.5 / 2.0) * (500e-9 / (1.0 / n_subap))  # +1.5 px shift
    opd_tilt = _linear_x_tilt_opd(1, n_res, 1.0, alpha, device)
    with torch.no_grad():
        frame_tilt = wfs(opd_tilt)
    cx_t, cy_t, _ = _box_centroids(frame_tilt, n_subap, n_pix_per_subap)
    assert torch.all(cx_t[:, full_interior] > 1.0)
    assert torch.allclose(cy_t[:, full_interior], torch.zeros_like(cy_t[:, full_interior]), atol=1e-5)


def test_frame_custom_npix_pad_and_crop_and_noise(tiny_sh_wfs_params, device):
    opd = 30e-9 * torch.randn(2, 16, 16, device=device)

    wfs_pad = ShackHartmannWFS(tiny_sh_wfs_params(Npix=32), device).eval()
    wfs_crop = ShackHartmannWFS(tiny_sh_wfs_params(Npix=20), device).eval()
    with torch.no_grad():
        f_pad = wfs_pad(opd)
        f_crop = wfs_crop(opd)
    assert f_pad.shape == (2, 32, 32)
    assert f_crop.shape == (2, 20, 20)
    assert torch.allclose(f_pad.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)
    assert torch.allclose(f_crop.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)

    # Noise path enabled when collapse_wvl=True, disabled when collapse_wvl=False
    wfs_noisy = ShackHartmannWFS(tiny_sh_wfs_params(use_noise=True), device).eval()
    wfs_noisy.SetPhotonsAndRON(1e4, 1.0)
    with torch.no_grad():
        f_noisy_1 = wfs_noisy(opd)
        f_noisy_2 = wfs_noisy(opd)
        f_diag_1 = wfs_noisy.Propagator(opd, collapse_wvl=False)
        f_diag_2 = wfs_noisy.Propagator(opd, collapse_wvl=False)
    assert not torch.allclose(f_noisy_1, f_noisy_2)
    assert torch.allclose(f_diag_1, f_diag_2)


def test_polychromatic_tilt_achromatic_and_width_scales(device):
    n_subap = 4
    n_res = 24
    n_pix_per_subap = 12
    sampling = 2.0
    d_tel = 1.0
    d_sub = d_tel / n_subap
    wls = [500e-9, 750e-9]
    lambda_c = 0.5 * (wls[0] + wls[1])

    params = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": wls,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "sampling": sampling,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()

    # Pure linear +x tilt shifting spots by +1.5 px at lambda_c (and achromatically at all wl)
    alpha = (1.5 / sampling) * (lambda_c / d_sub)
    opd = _linear_x_tilt_opd(2, n_res, d_tel, alpha, device)
    full_pupil = torch.ones(2, n_res, n_res, device=device)

    with torch.no_grad():
        frame_wvl = wfs.Propagator(opd, pupil=full_pupil, collapse_wvl=False)
        frame_sum = wfs.Propagator(opd, pupil=full_pupil, collapse_wvl=True)

    Npix = n_subap * n_pix_per_subap
    assert frame_wvl.shape == (2, 2, Npix, Npix)
    assert frame_sum.shape == (2, Npix, Npix)
    assert torch.allclose(frame_sum.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)
    assert torch.allclose(frame_wvl.sum(dim=(-2, -1)), torch.ones(2, 2, device=device), atol=1e-5)

    cx, cy, boxes = _box_centroids(frame_wvl, n_subap, n_pix_per_subap)
    valid = wfs.valid_subaps
    assert valid.any()
    # Achromatic centroids on valid subapertures: 500 nm vs 750 nm agree within 0.05 px
    assert torch.allclose(cx[:, 0, valid], cx[:, 1, valid], atol=0.05)
    assert torch.allclose(cy[:, 0, valid], cy[:, 1, valid], atol=0.05)

    # 750 nm spot is strictly dimmer at peak and broader (larger 2nd moment) than 500 nm
    peak_500 = boxes[:, 0].amax(dim=(-2, -1))
    peak_750 = boxes[:, 1].amax(dim=(-2, -1))
    assert torch.all(peak_750[:, valid] < peak_500[:, valid])

    coords = torch.arange(n_pix_per_subap, device=device, dtype=boxes.dtype) - (n_pix_per_subap - 1) / 2.0
    dx2 = (coords.view(1, 1, 1, 1, n_pix_per_subap) - cx.unsqueeze(-1).unsqueeze(-1)).pow(2)
    dy2 = (coords.view(1, 1, 1, n_pix_per_subap, 1) - cy.unsqueeze(-1).unsqueeze(-1)).pow(2)
    flux = boxes.sum(dim=(-2, -1))
    safe_flux = torch.where(flux > 0, flux, torch.ones_like(flux))
    var_r = ((boxes * (dx2 + dy2)).sum(dim=(-2, -1))) / safe_flux
    assert torch.all(var_r[:, 1, valid] > var_r[:, 0, valid])


def test_crosstalk_large_tilt_spillover_no_wraparound(device):
    n_subap = 4
    n_res = 32  # n_sub_px = 8 -> FFT half-FoV = 4 lambda/d_sub = 8 px > 0.65 * 8 = 5.2 px
    n_pix_per_subap = 8
    sampling = 2.0
    d_tel = 1.0
    wl = 500e-9
    d_sub = d_tel / n_subap

    base = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": wl,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "sampling": sampling,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs_iso = ShackHartmannWFS(dict(base, spotCrosstalk=False), device).eval()
    wfs_xt = ShackHartmannWFS(dict(base, spotCrosstalk=True), device).eval()

    # Shift spot by +0.65 * nPixPerSubap = +5.2 px toward the +x neighbor subaperture
    shift_px = 0.65 * n_pix_per_subap
    alpha = (shift_px / sampling) * (wl / d_sub)
    opd = _linear_x_tilt_opd(1, n_res, d_tel, alpha, device)

    # Illuminate only source subaperture (1, 1) so spillover into (1, 2) is unambiguous
    pupil = torch.zeros(1, n_res, n_res, device=device)
    pupil[:, 8:16, 8:16] = 1.0

    with torch.no_grad():
        f_iso = wfs_iso(opd, pupil=pupil)
        f_xt = wfs_xt(opd, pupil=pupil)

    P = n_pix_per_subap
    boxes_iso = f_iso.reshape(1, n_subap, P, n_subap, P).movedim(-3, -2)
    boxes_xt = f_xt.reshape(1, n_subap, P, n_subap, P).movedim(-3, -2)

    neighbor_flux_iso = boxes_iso[0, 1, 2].sum().item()
    neighbor_flux_xt = boxes_xt[0, 1, 2].sum().item()
    assert neighbor_flux_iso == pytest.approx(0.0, abs=1e-7)
    assert neighbor_flux_xt > 0.5  # majority of shifted spot lands in neighbor (1, 2)

    # Opposite (-x) edge of source subaperture (1, 1) must have no wrap-around spike
    src_left_edge_xt = boxes_xt[0, 1, 1, :, :2].sum().item()
    assert src_left_edge_xt < 0.05 * neighbor_flux_xt


# ---------------------------------------------------------------------------
# 1.3 Masked/zero pupil finite gradients & float64/complex128 gradcheck
# ---------------------------------------------------------------------------

def test_frame_masked_and_zero_pupil_finite_gradients(tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=4,
            n_pix_per_subap=6,
            n_res=16,
            central_obstruction=0.3,
        ),
        device,
    )
    wl = torch.tensor([500e-9, 700e-9], device=device, requires_grad=True)
    wfs.wavelength = wl

    # Annular pupil (centralObstruction=0.3) multiplied by half-plane mask
    half_mask = torch.ones(2, 16, 16, device=device)
    half_mask[:, :, :8] = 0.0
    opd = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()

    frame = wfs(opd, pupil=half_mask)
    assert torch.isfinite(frame).all()
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None and torch.isfinite(opd.grad).all()
    assert wl.grad is not None and torch.isfinite(wl.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))

    # All-zero pupil edge case: output is 0.0 and gradients are finite (non-NaN)
    wl_zero = torch.tensor([500e-9, 700e-9], device=device, requires_grad=True)
    wfs.wavelength = wl_zero
    opd_zero = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    zero_pupil = torch.zeros(2, 16, 16, device=device)

    frame_zero = wfs(opd_zero, pupil=zero_pupil)
    assert torch.all(frame_zero == 0.0)
    frame_zero.pow(2).sum().backward()
    assert opd_zero.grad is not None and torch.isfinite(opd_zero.grad).all()
    assert wl_zero.grad is not None and torch.isfinite(wl_zero.grad).all()


@pytest.mark.parametrize(
    "case_id,kwargs",
    [
        ("divisible", {"n_res": 8, "n_subap": 2, "n_pix_per_subap": 4, "spot_crosstalk": False, "wavelength": 635e-9}),
        ("non_divisible", {"n_res": 7, "n_subap": 2, "n_pix_per_subap": 4, "spot_crosstalk": False, "wavelength": 635e-9}),
        ("crosstalk", {"n_res": 8, "n_subap": 2, "n_pix_per_subap": 4, "spot_crosstalk": True, "wavelength": 635e-9}),
        ("polychromatic", {"n_res": 8, "n_subap": 2, "n_pix_per_subap": 4, "spot_crosstalk": False, "wavelength": [500e-9, 750e-9]}),
    ],
)
def test_frame_gradcheck_float64(case_id, kwargs, tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(tiny_sh_wfs_params(**kwargs), device).double().eval()

    # Scale OPD in 100 nm units so opd ~ 50e-9 m RMS while eps=1e-6 perturbs
    # phase by ~1e-6 rad (well within the linear finite-difference regime).
    opd_scale = 1e-7
    n_res = kwargs["n_res"]
    opd_units = (
        0.5 * torch.randn(1, n_res, n_res, device=device, dtype=torch.float64)
    ).requires_grad_()

    sample_out = wfs(opd_units * opd_scale)
    assert sample_out.dtype == torch.float64

    assert torch.autograd.gradcheck(
        lambda x: wfs(x * opd_scale),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


# ---------------------------------------------------------------------------
# 2.1 Stateless differentiable slope helpers (ExtractSlopes, GetSlopes, Pack/Unpack)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_pix_per_subap", [8, 9])
def test_slopes_flat_wavefront_zero_even_odd(n_pix_per_subap, device):
    n_subap = 6
    n_res = 24
    params = {
        "Nres": n_res,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    opd_flat = torch.zeros(2, n_res, n_res, device=device)

    with torch.no_grad():
        slopes = wfs.GetSlopes(opd_flat)
        slopes_all = wfs.GetSlopes(opd_flat, valid_mask=False)
        slopes_2d = wfs.ExtractSlopes(wfs.reference_intensity)

    assert slopes.shape == (2, 2, n_subap, n_subap)
    assert slopes_2d.shape == (2, n_subap, n_subap)
    assert torch.allclose(slopes, torch.zeros_like(slopes), atol=1e-5)
    assert torch.allclose(slopes_all, torch.zeros_like(slopes_all), atol=1e-5)
    assert torch.allclose(slopes_2d, torch.zeros_like(slopes_2d), atol=1e-5)


def test_tilt_analytical_spot_shift_and_subtract_reference(device):
    # Exact spec.md scenario:
    # D = 1.0 m, nSubap = 4 (d_sub = 0.25 m), Wavelength = 500e-9 m,
    # sampling = 2.0 px / (lambda / d_sub), nPixPerSubap = 12,
    # linear column-axis tilt OPD with PTV = 4.0 * 500e-9 m across D
    # (1.0 lambda / d_sub -> analytical spot shift = +2.0 px in x, 0.0 px in y).
    d_tel = 1.0
    n_subap = 4
    n_res = 32
    wl = 500e-9
    sampling = 2.0
    n_pix_per_subap = 12

    params = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": wl,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "sampling": sampling,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()

    # Linear column-axis tilt with exact peak-to-valley 4.0 * 500e-9 m across D
    # (matching Utils.MakePupil's linspace(-D/2, D/2, Nres) grid convention).
    x_lin = torch.linspace(-d_tel / 2.0, d_tel / 2.0, n_res, device=device)
    opd_tilt = (4.0 * wl / d_tel * x_lin).view(1, 1, n_res).expand(2, n_res, n_res).clone()

    with torch.no_grad():
        frame = wfs(opd_tilt)
        slopes = wfs.ExtractSlopes(frame)
        slopes_sub = wfs.GetSlopes(opd_tilt, subtract_reference=True)
        slopes_zero_sub = wfs.GetSlopes(
            torch.zeros(2, n_res, n_res, device=device), subtract_reference=True
        )

    # Identify fully illuminated interior subapertures
    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = sub_illum == 1.0
    assert interior.sum().item() == 4

    sx_int = slopes[:, 0, interior]
    sy_int = slopes[:, 1, interior]
    assert torch.allclose(sx_int, torch.full_like(sx_int, 2.0), rtol=0.05)
    assert torch.allclose(sy_int, torch.zeros_like(sy_int), atol=1e-4)

    # With exact per-pixel slope and softplus wing suppression, CoG hits 2.000 px
    opd_exact_slope = _linear_x_tilt_opd(2, n_res, d_tel, (4.0 * wl) / d_tel, device)
    with torch.no_grad():
        slopes_thr = wfs.GetSlopes(opd_exact_slope, threshold=5e-4, softness=100.0)
    assert torch.allclose(
        slopes_thr[:, 0, interior],
        torch.full_like(sx_int, 2.0),
        atol=1e-3,
    )

    # subtract_reference yields exact 0 on flat wavefront and matches raw on nominal zero-ref tilt
    assert torch.allclose(slopes_zero_sub, torch.zeros_like(slopes_zero_sub), atol=1e-6)
    assert torch.allclose(slopes_sub, slopes, atol=1e-5)


def test_pack_unpack_slopes_roundtrip_and_gradients(tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=6, n_pix_per_subap=6, n_res=24, central_obstruction=0.3),
        device,
    )
    n_valid = wfs.nValidSubap
    assert 0 < n_valid < 36  # both valid and invalid subapertures present

    raw_3d = torch.randn(3, 2, 6, 6, device=device, requires_grad=True)
    packed = wfs.PackSlopes(raw_3d)
    assert packed.shape == (3, 2 * n_valid)

    unpacked = wfs.UnpackSlopes(packed)
    assert unpacked.shape == (3, 2, 6, 6)

    valid = wfs.valid_subaps
    invalid = ~valid
    assert torch.allclose(unpacked[:, :, valid], raw_3d[:, :, valid], atol=0.0)
    assert torch.all(unpacked[:, :, invalid] == 0.0)

    # Differentiable backward through PackSlopes -> UnpackSlopes
    weights = torch.randn_like(unpacked)
    (unpacked * weights).sum().backward()
    assert raw_3d.grad is not None
    assert torch.allclose(raw_3d.grad[:, :, valid], weights[:, :, valid], atol=1e-6)
    assert torch.all(raw_3d.grad[:, :, invalid] == 0.0)

    # Unbatched 2D slope map (2, nSubap, nSubap)
    raw_2d = torch.randn(2, 6, 6, device=device)
    packed_2d = wfs.PackSlopes(raw_2d)
    assert packed_2d.shape == (2 * n_valid,)
    unpacked_2d = wfs.UnpackSlopes(packed_2d)
    assert unpacked_2d.shape == (2, 6, 6)
    assert torch.allclose(unpacked_2d[:, valid], raw_2d[:, valid], atol=0.0)
    assert torch.all(unpacked_2d[:, invalid] == 0.0)


# ---------------------------------------------------------------------------
# 2.2 Linear-regime BuildInteractionMatrix & full-frame reconstruction
# ---------------------------------------------------------------------------

def test_reconstruction_full_frame_zernike_and_meter_scaled(tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=8, n_res=16, sampling=2.0),
        device,
    ).eval()
    wfs.BuildReferenceIntensity()

    # Raw unit-RMS Zernike modes (tip, tilt, defocus, oblique & vertical astigmatism)
    _, z_modes = Zernike(wfs.pupil, j=6)
    z_modes = z_modes[1:].to(device=device)  # skip piston -> (5, 16, 16)

    # Single-mode iMat must keep 3-D shape (1, Npix, Npix)
    wfs.BuildInteractionMatrix(z_modes[:1])
    assert wfs.iMat.shape == (1, wfs.Npix, wfs.Npix)

    # Multi-mode raw Zernike reconstruction (coefficients in meters)
    wfs.BuildReconstructionMatrix(z_modes)
    assert wfs.iMat.shape == (5, wfs.Npix, wfs.Npix)

    ref_rec = wfs.GetReconstructedOPD(wfs.reference_intensity)
    assert torch.allclose(ref_rec, torch.zeros_like(ref_rec), atol=1e-12)

    true_m = torch.tensor(
        [[12e-9, -8e-9, 6e-9, -5e-9, 7e-9], [-9e-9, 10e-9, -4e-9, 6e-9, -3e-9]],
        device=device,
    )
    opd = torch.einsum("bm,mhw->bhw", true_m, z_modes)
    with torch.no_grad():
        frame = wfs(opd)
    rec_m = wfs.GetReconstructedOPD(frame)
    assert torch.allclose(rec_m, true_m, rtol=0.05, atol=1e-9)

    # Meter-scaled modes (mimicking dm(M2C.T) ~ 1e-6 m -> uses delta=0.01)
    dm_like_modes = z_modes * 1e-6
    wfs.BuildReconstructionMatrix(dm_like_modes)
    assert wfs.iMat.shape == (5, wfs.Npix, wfs.Npix)

    true_dm_coefs = true_m / 1e-6  # dimensionless O(0.01)
    opd_dm = torch.einsum("bm,mhw->bhw", true_dm_coefs, dm_like_modes)
    with torch.no_grad():
        frame_dm = wfs(opd_dm)
    rec_dm_coefs = wfs.GetReconstructedOPD(frame_dm)
    assert torch.allclose(rec_dm_coefs, true_dm_coefs, rtol=0.05, atol=1e-3)


# ---------------------------------------------------------------------------
# 2.3 Masked-pupil gradient safety & float64 gradcheck for ExtractSlopes / GetSlopes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "slope_kwargs",
    [
        {},
        {"threshold": 5e-4, "softness": 50.0},
        {"window": 2.0},
        {"threshold": 5e-4, "softness": 50.0, "window": 2.0},
    ],
)
def test_slopes_masked_and_zero_pupil_finite_gradients(slope_kwargs, tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=4,
            n_pix_per_subap=6,
            n_res=16,
            central_obstruction=0.3,
        ),
        device,
    )
    wl = torch.tensor([500e-9, 700e-9], device=device, requires_grad=True)
    wfs.wavelength = wl

    # Annular pupil (centralObstruction=0.3) multiplied by half-plane mask
    half_mask = torch.ones(2, 16, 16, device=device)
    half_mask[:, :, :8] = 0.0
    opd = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()

    slopes = wfs.GetSlopes(opd, pupil=half_mask, **slope_kwargs)
    assert slopes.shape == (2, 2, 4, 4)
    assert torch.isfinite(slopes).all()
    # Left half of subapertures (cols 0, 1) is completely occluded -> 0.0 px
    assert torch.all(slopes[:, :, :, :2] == 0.0)

    slopes.pow(2).sum().backward()
    assert opd.grad is not None and torch.isfinite(opd.grad).all()
    assert wl.grad is not None and torch.isfinite(wl.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))

    # All-zero pupil edge case
    wl_zero = torch.tensor([500e-9, 700e-9], device=device, requires_grad=True)
    wfs.wavelength = wl_zero
    opd_zero = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    zero_pupil = torch.zeros(2, 16, 16, device=device)

    slopes_zero = wfs.GetSlopes(opd_zero, pupil=zero_pupil, **slope_kwargs)
    assert torch.all(slopes_zero == 0.0)
    slopes_zero.pow(2).sum().backward()
    assert opd_zero.grad is not None and torch.isfinite(opd_zero.grad).all()
    assert wl_zero.grad is not None and torch.isfinite(wl_zero.grad).all()


@pytest.mark.parametrize(
    "case_id,slope_kwargs",
    [
        ("linear_cog", {}),
        ("softplus_threshold", {"threshold": 2e-3, "softness": 50.0}),
        ("gaussian_window", {"window": 1.5}),
        ("softplus_and_window", {"threshold": 2e-3, "softness": 50.0, "window": 1.5}),
    ],
)
def test_slopes_gradcheck_float64(case_id, slope_kwargs, tiny_sh_wfs_params, device):
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_res=8, n_subap=2, n_pix_per_subap=4, sampling=2.0),
        device,
    ).double().eval()

    opd_scale = 1e-7
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)
    ).requires_grad_()

    out = wfs.GetSlopes(opd_units * opd_scale, **slope_kwargs)
    assert out.dtype == torch.float64

    assert torch.autograd.gradcheck(
        lambda x: wfs.GetSlopes(x * opd_scale, **slope_kwargs),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
