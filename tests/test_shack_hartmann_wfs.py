"""Tests for AI4AO.ShackHartmannWFS."""
import math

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


# ---------------------------------------------------------------------------
# 3.1 Learnable MLA-to-detector geometric misregistration, RoughCalibration, Save/Load
# ---------------------------------------------------------------------------

def test_misreg_properties_apply_get_save_load_and_set_frozen(
    tiny_sh_wfs_params, tmp_path, device
):
    init_misreg = {
        "rotationAngle": 7.5,
        "shiftX": 1.25,
        "shiftY": -0.75,
        "anamorphosisAngle": 18.0,
        "radialScaling": 2.5,
        "tangentialScaling": -1.5,
    }
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=8, n_res=16),
        device,
        misreg=init_misreg,
        per_subap_calibration=True,
    )

    misreg_out, wfs_dict = wfs.GetMisreg()
    for key, val in init_misreg.items():
        assert misreg_out[key] == pytest.approx(val, abs=1e-5)
    assert wfs_dict["FlipLeftRight"] is False
    assert wfs_dict["FlipTopBottom"] is False
    assert wfs_dict["nSubapModes"] == 3
    assert wfs_dict["per_subap_calibration"] is True
    assert len(wfs_dict["subapAberrations"]) == 3

    # pupil_centers tracks rounded (Npix//2 + shiftY, Npix//2 + shiftX)
    expected_center = np.array(
        [[round(wfs.Npix // 2 - 0.75), round(wfs.Npix // 2 + 1.25)]], dtype=np.int32
    )
    assert np.array_equal(wfs.pupil_centers, expected_center)

    # Property setters (including 4-D grid_shift compatibility with DeformableMirror)
    wfs.rotationAngle = -12.0
    wfs.grid_shift = torch.tensor([[[[0.5]], [[-0.25]]]])
    wfs.radialScaling = 0.03
    wfs.tangentialScaling = -0.02
    wfs.anamorphosisAngle = 25.0
    wfs.flip_lr = True
    wfs.flip_tb = False
    wfs.subapAberrations = torch.randn(16, 3, device=device) * 40e-9

    assert wfs.rotationAngle.item() == pytest.approx(-12.0, abs=1e-5)
    assert torch.allclose(
        wfs.grid_shift.cpu(), torch.tensor([0.5, -0.25]), atol=1e-5
    )
    assert wfs.radialScaling.item() == pytest.approx(0.03, abs=1e-5)
    assert wfs.tangentialScaling.item() == pytest.approx(-0.02, abs=1e-5)
    assert wfs.anamorphosisAngle.item() == pytest.approx(25.0, abs=1e-5)

    # SaveCalibration / LoadCalibration round-trip
    ckpt_path = tmp_path / "sh_cal.pt"
    wfs.SaveCalibration(str(ckpt_path))

    wfs_loaded = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=8, n_res=16),
        device,
    )
    wfs_loaded.LoadCalibration(str(ckpt_path))
    misreg_a, cfg_a = wfs.GetMisreg()
    misreg_b, cfg_b = wfs_loaded.GetMisreg()
    for key in misreg_a:
        assert misreg_b[key] == pytest.approx(misreg_a[key], abs=1e-5)
    assert cfg_b["FlipLeftRight"] == cfg_a["FlipLeftRight"]
    assert cfg_b["FlipTopBottom"] == cfg_a["FlipTopBottom"]
    assert cfg_b["per_subap_calibration"] == cfg_a["per_subap_calibration"]
    assert torch.allclose(wfs_loaded.subapAberrations, wfs.subapAberrations, atol=1e-12)

    opd = 30e-9 * torch.randn(2, 16, 16, device=device)
    with torch.no_grad():
        assert torch.allclose(wfs.eval()(opd), wfs_loaded.eval()(opd), atol=1e-6)

    # eval() / train() set_frozen preserves a manually frozen parameter
    wfs_loaded.train()
    wfs_loaded._rotationAngle.requires_grad_(False)
    wfs_loaded.eval()
    assert not any(p.requires_grad for p in wfs_loaded.parameters())
    wfs_loaded.train()
    assert not wfs_loaded._rotationAngle.requires_grad
    assert wfs_loaded._grid_shift.requires_grad
    assert wfs_loaded._subapAberrations.requires_grad


def test_misreg_shift_offsets_reference_centroids(device):
    # Exact spec.md:61-64: shiftX = +1.25 px, shiftY = -0.75 px on flat 0.0 m
    # wavefront with nPixPerSubap = 10 -> interior valid reference centroids
    # equal (+1.25, -0.75) px within atol = 0.05 px.
    params = {
        "Nres": 24,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": 4,
        "nPixPerSubap": 10,
        "sampling": 0.8,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(
        params,
        device,
        misreg={"shiftX": 1.25, "shiftY": -0.75},
    ).eval()
    wfs.BuildReferenceIntensity()

    with torch.no_grad():
        ref_slopes = wfs.ExtractSlopes(wfs.reference_intensity[None])

    sub_illum = (
        wfs.pupil.float()
        .view(4, wfs.n_sub_px, 4, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = (sub_illum == 1.0) & wfs.valid_subaps
    assert interior.sum().item() == 4

    sx = ref_slopes[0, 0, interior]
    sy = ref_slopes[0, 1, interior]
    assert torch.allclose(sx, torch.full_like(sx, 1.25), atol=0.05)
    assert torch.allclose(sy, torch.full_like(sy, -0.75), atol=0.05)


def test_misreg_rotation_couples_orthogonal_spot_displacements(device):
    # Exact spec.md:66-69: rotationAngle = 5.0 deg and pure x-tilt OPD ->
    # differential centroids (sx, sy) have atan2(sy, sx) == 5.0 deg within 0.3 deg.
    n_subap = 4
    n_res = 24
    wl = 500e-9
    d_tel = 1.0
    sampling = 1.5
    params = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": wl,
        "nSubap": n_subap,
        "nPixPerSubap": 12,
        "sampling": sampling,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(
        params,
        device,
        misreg={"rotationAngle": 5.0},
    ).eval()
    wfs.BuildReferenceIntensity()

    # Pure +x tilt (~1.5 px shift along MLA x axis)
    alpha = (1.5 / sampling) * (wl / (d_tel / n_subap))
    opd_tilt = _linear_x_tilt_opd(1, n_res, d_tel, alpha, device)

    with torch.no_grad():
        diff_slopes = wfs.GetSlopes(opd_tilt, subtract_reference=True)

    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = (sub_illum == 1.0) & wfs.valid_subaps
    assert interior.sum().item() == 4

    sx = diff_slopes[0, 0, interior]
    sy = diff_slopes[0, 1, interior]
    angles_deg = torch.rad2deg(torch.atan2(sy, sx))
    assert torch.allclose(angles_deg, torch.full_like(angles_deg, 5.0), atol=0.3)


def test_rough_calibration_recovers_90deg_and_flip_lr(tiny_sh_wfs_params, device):
    # Exact spec.md:71-74: recover rotationAngle=90.0 deg and flip_lr=True on
    # both 3-D iMat target and asymmetric 2-D reference_intensity target.
    base_params = tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=6, n_res=16)

    bench = ShackHartmannWFS(
        dict(base_params, FlipLeftRight=True, FlipTopBottom=False),
        device,
        misreg={"rotationAngle": 90.0},
    ).eval()
    bench.BuildReferenceIntensity()

    _, z_modes = Zernike(bench.pupil, j=6)
    z_modes = z_modes[1:].to(device=device)  # (5, 16, 16)
    bench.BuildInteractionMatrix(z_modes, single_pass=True)

    # Case A: 3-D interaction matrix target
    twin_3d = ShackHartmannWFS(base_params, device).eval()
    result_3d = twin_3d.RoughCalibration(bench.iMat, modes=z_modes)
    assert twin_3d.rotationAngle.item() == pytest.approx(90.0, abs=1e-5)
    assert twin_3d.flip_lr is True
    assert twin_3d.flip_tb is False
    assert result_3d["loss"] < 1e-10

    # Case B: 2-D reference_intensity target with asymmetric pupil/OPD landmark
    asym_pupil = bench.pupil.float().clone()
    asym_pupil[:6, :8] = 0.0
    asym_pupil[:4, 10:] = 0.0
    bench.BuildReferenceIntensity(pupil=asym_pupil)

    twin_2d = ShackHartmannWFS(base_params, device).eval()
    result_2d = twin_2d.RoughCalibration(bench.reference_intensity, pupil=asym_pupil)
    assert twin_2d.rotationAngle.item() == pytest.approx(90.0, abs=1e-5)
    assert twin_2d.flip_lr is True
    assert twin_2d.flip_tb is False
    assert result_2d["loss"] < 1e-10


# ---------------------------------------------------------------------------
# 3.2 Learnable local subaperture Zernike aberrations (j >= 4)
# ---------------------------------------------------------------------------

def test_subap_aberration_defocus_broadening_and_gradient_tying(device):
    # Exact spec.md:79-87: 100 nm RMS defocus (j=4) lowers peak spot intensity
    # strictly vs 0.0 m while ExtractSlopes raw centroids remain 0.0 px (atol=1e-5).
    n_subap = 4
    n_res = 24  # n_sub_px = 6
    params = {
        "Nres": n_res,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": n_subap,
        "nPixPerSubap": 10,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
        "nSubapModes": 3,
    }
    wfs = ShackHartmannWFS(params, device, per_subap_calibration=False).eval()

    # Verify subap_zernike_basis unit RMS and orthogonality to piston/tip/tilt
    basis = wfs.subap_zernike_basis
    assert basis.shape == (3, 6, 6)
    coords = torch.linspace(-1.0, 1.0, 6, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    for m in range(3):
        z = basis[m]
        assert z.mean().abs().item() < 1e-6
        assert (z * xx).mean().abs().item() < 1e-6
        assert (z * yy).mean().abs().item() < 1e-6
        assert z.pow(2).mean().sqrt().item() == pytest.approx(1.0, abs=1e-5)

    opd_flat = torch.zeros(1, n_res, n_res, device=device)
    with torch.no_grad():
        frame_0 = wfs(opd_flat)
        slopes_0 = wfs.ExtractSlopes(frame_0)

    wfs.subapAberrations = torch.tensor([100e-9, 0.0, 0.0], device=device)
    with torch.no_grad():
        frame_def = wfs(opd_flat)
        slopes_def = wfs.ExtractSlopes(frame_def)

    assert frame_def.max().item() < frame_0.max().item()
    assert torch.allclose(slopes_0, torch.zeros_like(slopes_0), atol=1e-5)

    # On every fully illuminated (symmetrically illuminated) subaperture, pure
    # defocus broadens spots symmetrically with zero centroid shift (< 1e-5 px).
    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = sub_illum == 1.0
    assert interior.sum().item() == 4
    assert torch.allclose(
        slopes_def[:, :, interior],
        torch.zeros_like(slopes_def[:, :, interior]),
        atol=1e-5,
    )

    # Non-uniformly weighted loss over detector subaperture regions:
    # per_subap_calibration=False -> identical gradients across all lenslets
    # per_subap_calibration=True  -> distinct gradients across lenslets
    spatial_weight = torch.linspace(0.5, 2.5, wfs.Npix, device=device).view(1, 1, -1)
    opd_probe = 25e-9 * torch.randn(1, n_res, n_res, device=device)

    wfs.train()
    wfs.per_subap_calibration = False
    wfs.zero_grad()
    loss_global = (wfs(opd_probe).pow(2) * spatial_weight).sum()
    loss_global.backward()
    grad_global = wfs._subapAberrations.grad.detach().clone()
    assert torch.isfinite(grad_global).all()
    assert not torch.allclose(grad_global, torch.zeros_like(grad_global))
    assert torch.allclose(
        grad_global, grad_global[:1].expand_as(grad_global), atol=1e-6
    )

    wfs.per_subap_calibration = True
    wfs.zero_grad()
    loss_local = (wfs(opd_probe).pow(2) * spatial_weight).sum()
    loss_local.backward()
    grad_local = wfs._subapAberrations.grad.detach().clone()
    assert torch.isfinite(grad_local).all()
    assert not torch.allclose(
        grad_local, grad_local[:1].expand_as(grad_local), atol=1e-6
    )


# ---------------------------------------------------------------------------
# 3.3 Masked-pupil backward safety & float64 gradcheck for all learnable params
# ---------------------------------------------------------------------------

def test_misreg_and_subap_aberration_masked_pupil_finite_gradients(
    tiny_sh_wfs_params, device
):
    misreg = {
        "rotationAngle": 7.3,
        "shiftX": 0.37,
        "shiftY": -0.23,
        "radialScaling": 2.1,
        "tangentialScaling": -1.4,
        "anamorphosisAngle": 13.0,
    }
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=4,
            n_pix_per_subap=6,
            n_res=16,
            central_obstruction=0.3,
        ),
        device,
        misreg=misreg,
        per_subap_calibration=True,
    ).train()
    wfs.subapAberrations = torch.tensor([40e-9, -20e-9, 15e-9], device=device)

    half_mask = torch.ones(2, 16, 16, device=device)
    half_mask[:, :, :8] = 0.0

    param_names = [
        "_rotationAngle",
        "_grid_shift",
        "_radialScaling",
        "_tangentialScaling",
        "_anamorphosisAngle",
        "_subapAberrations",
    ]

    # Backward through 2-D frame forward()
    opd_f = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    wfs.zero_grad()
    frame = wfs(opd_f, pupil=half_mask)
    assert torch.isfinite(frame).all()
    torch.var(frame, dim=(-2, -1)).sum().backward()
    assert opd_f.grad is not None and torch.isfinite(opd_f.grad).all()
    for name in param_names:
        g = getattr(wfs, name).grad
        assert g is not None, f"{name} got no gradient through forward()"
        assert torch.isfinite(g).all(), f"{name} got non-finite gradient through forward()"

    # Backward through GetSlopes() with softplus thresholding
    opd_s = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    wfs.zero_grad()
    slopes = wfs.GetSlopes(opd_s, pupil=half_mask, threshold=5e-4, softness=50.0)
    assert torch.isfinite(slopes).all()
    slopes.pow(2).sum().backward()
    assert opd_s.grad is not None and torch.isfinite(opd_s.grad).all()
    for name in param_names:
        g = getattr(wfs, name).grad
        assert g is not None, f"{name} got no gradient through GetSlopes()"
        assert torch.isfinite(g).all(), f"{name} got non-finite gradient through GetSlopes()"


@pytest.mark.parametrize("mode", ["frame", "slopes_softplus"])
def test_misreg_and_subap_aberration_gradcheck_float64(
    mode, tiny_sh_wfs_params, device
):
    misreg = {
        "rotationAngle": 7.3,
        "shiftX": 0.37,
        "shiftY": -0.23,
        "radialScaling": 2.1,
        "tangentialScaling": -1.4,
        "anamorphosisAngle": 13.0,
    }
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_res=8, n_subap=2, n_pix_per_subap=4, sampling=2.0),
        device,
        misreg=misreg,
        per_subap_calibration=False,
    ).double()
    wfs.subapAberrations = torch.tensor([35e-9, -15e-9, 20e-9], device=device, dtype=torch.float64)
    wfs.train()  # keep all learnable parameters requires_grad=True

    opd_scale = 1e-7
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)
    ).requires_grad_()

    inputs = (
        opd_units,
        wfs._rotationAngle,
        wfs._grid_shift,
        wfs._radialScaling,
        wfs._tangentialScaling,
        wfs._anamorphosisAngle,
        wfs._subapAberrations,
    )

    if mode == "frame":
        fn = lambda x, *_: wfs.Propagator(x * opd_scale)
    else:
        fn = lambda x, *_: wfs.ExtractSlopes(
            wfs.Propagator(x * opd_scale), threshold=2e-3, softness=50.0
        )

    out = fn(*inputs)
    assert out.dtype == torch.float64

    assert torch.autograd.gradcheck(
        fn,
        inputs,
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


# ---------------------------------------------------------------------------
# 4.1 Pipeline integration: FramePreprocess, Trainer, Physics_loss, GDReconstructor
# ---------------------------------------------------------------------------

def test_trainer_and_preprocess_closed_loop_cnn_and_evaluate(
    tiny_sh_wfs_params, tiny_preprocess_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    import torch.nn as nn

    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.FramePreprocess import FramePreprocess
    from AI4AO.LossFunctions import LogResidualVarianceLoss, Physics_loss
    from AI4AO.PhaseDataset import PhaseDataset
    from AI4AO.Trainer import Stage, Trainer, TrainingRun

    wfs_params = tiny_sh_wfs_params(
        n_subap=4,
        n_pix_per_subap=6,
        n_res=16,
        sampling=2.0,
    )
    preprocess_params = tiny_preprocess_params(extractPad=0, binFactor=1)
    wfs = ShackHartmannWFS(wfs_params, device).eval()
    dm = DeformableMirror(wfs_params, tiny_dm_params, device).eval()
    dataset = PhaseDataset(
        wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
    )

    fp = FramePreprocess(preprocess_params, wfs, device)
    wfs.BuildReferenceIntensity()
    fp.ProcessReference(wfs.reference_intensity)
    assert fp.Ncrop == 24
    assert fp.Nout == 24

    M2C = dm.MakeZernikeM2C()  # (totalAct, Nmodes)
    n_modes = M2C.shape[1]

    class _TinySHCNN(nn.Module):
        def __init__(self, n_out, n_modes):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 4, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.head = nn.Linear(4 * 4 * 4, n_modes)

        def forward(self, x):
            return self.head(self.conv(x).flatten(start_dim=1))

    cnn = _TinySHCNN(fp.Nout, n_modes).to(device)
    loss_fn = (
        LogResidualVarianceLoss(dataset.pupil, dataset.wavelength)
        + 0.1 * Physics_loss(wfs)
    )
    optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-2)

    trainer = Trainer(
        wfs=wfs,
        framePreprocessor=fp,
        dm=dm,
        M2C=M2C,
        phaseReconstructor=cnn,
        dataset=dataset,
        loss=loss_fn,
    )

    # Check preprocessed frame shape & closed-loop backward gradients on all CNN weights
    draw = trainer.draw_step(closed_loop_iterations=2)
    assert draw.frames0.shape == (tiny_atmos_params["Nphases"], 1, fp.Nout, fp.Nout)

    optimizer.zero_grad()
    cl_loss, _ = trainer.closed_loop_loss(cnn, loss_fn, draw, delay=1)
    assert torch.isfinite(cl_loss)
    cl_loss.backward()
    for name, p in cnn.named_parameters():
        assert p.grad is not None, f"CNN param {name} got no gradient"
        assert torch.isfinite(p.grad).all(), f"CNN param {name} got non-finite grad"
        assert not torch.allclose(p.grad, torch.zeros_like(p.grad)), f"CNN param {name} got zero grad"

    # Full train_many + evaluate_many alongside "linear" reference
    init_head = cnn.head.weight.detach().clone()
    run = TrainingRun(name="sh_cnn", model=cnn, loss=loss_fn)
    report = trainer.train_many([run], [Stage(frames=2, closed_loop_iterations=1)], delay=1, seed=0)
    assert torch.isfinite(report.runs["sh_cnn"].loss[0]).all()
    assert not torch.allclose(cnn.head.weight, init_head)

    eval_report = trainer.evaluate_many(
        {"sh_cnn": cnn},
        seeds=[0],
        n_steps=4,
        dataset=dataset,
        references=("linear",),
        psf_sampling=2,
        psf_fov=10,
    )
    assert np.isfinite(eval_report.nm_rms["sh_cnn"][0])
    assert np.isfinite(eval_report.nm_rms["linear"][0])


def test_gd_reconstructor_with_shack_hartmann_wfs(
    tiny_sh_wfs_params, tiny_dm_params, device
):
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.GDReconstructor import GDReconstructor

    wfs_params = tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=8, n_res=16, sampling=2.0)
    wfs = ShackHartmannWFS(wfs_params, device).eval()
    dm = DeformableMirror(wfs_params, tiny_dm_params, device).eval()

    M2C = dm.MakeZernikeM2C()[:, :5]  # low-order tip/tilt/defocus/astigmatism
    mode_scale = torch.full((5,), 1e-2, device=device)

    c_true = torch.tensor([[0.15, -0.10, 0.08, -0.06, 0.07]], device=device)
    with torch.no_grad():
        opd_true = dm.GetDMShape(c_true @ M2C.T)
        target_frame = wfs(opd_true)
        zero_frame = wfs(torch.zeros_like(opd_true))
        init_rel_err = (
            (zero_frame - target_frame).pow(2).sum() / target_frame.pow(2).sum()
        ).item()

    gd = GDReconstructor(wfs, dm, M2C, mode_scale=mode_scale, n_iter=60, lr_dm=0.15)
    c_est = gd(target_frame)

    assert c_est.shape == c_true.shape
    assert torch.isfinite(c_est).all()
    assert gd.loss[0].item() < 0.1 * init_rel_err
    assert torch.allclose(c_est, c_true, atol=0.05)


# ---------------------------------------------------------------------------
# 4.2 Out-of-the-box TwinCalibrator bench calibration (no TwinCalibrator/DM edits)
# ---------------------------------------------------------------------------

def test_twin_calibrator_bench_calibration_shack_hartmann(
    tiny_sh_wfs_params, tiny_dm_params, tmp_path, device
):
    import matplotlib.pyplot as plt

    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.TwinCalibrator import TwinCalibrator

    wfs_params = tiny_sh_wfs_params(
        n_subap=4, n_pix_per_subap=8, n_res=16, sampling=2.0
    )

    # Synthetic misregistered bench: MLA rotation + shift + subap defocus,
    # plus DM with 90-deg mounting rotation + small fine shift/rotation offset.
    bench_wfs = ShackHartmannWFS(
        wfs_params,
        device,
        misreg={"rotationAngle": 3.0, "shiftX": 0.45, "shiftY": -0.35},
    ).eval()
    bench_wfs.subapAberrations = torch.tensor([60e-9, 0.0, 0.0], device=device)
    bench_wfs.BuildReferenceIntensity()
    bench_ref = bench_wfs.reference_intensity.detach().clone()

    bench_dm_misreg = {
        "rotationAngle": 92.5,
        "shiftX": 0.02,
        "shiftY": -0.015,
        "anamorphosisAngle": 0.0,
        "radialScaling": 0.0,
        "tangentialScaling": 0.0,
    }
    bench_dm = DeformableMirror(
        wfs_params, tiny_dm_params, device, misreg=bench_dm_misreg
    ).eval()
    M2C = bench_dm.MakeZernikeM2C()  # (totalAct, Nmodes=8)
    n_modes = M2C.shape[1]

    with torch.no_grad():
        bench_modes = bench_dm(M2C.T)
        bench_wfs.BuildInteractionMatrix(bench_modes)
        bench_iMat = bench_wfs.iMat.detach().clone()
    assert bench_iMat.shape == (n_modes, bench_wfs.Npix, bench_wfs.Npix)

    # Uncalibrated digital twin starting at nominal zero misregistration
    twin_wfs = ShackHartmannWFS(wfs_params, device).eval()
    twin_dm = DeformableMirror(wfs_params, tiny_dm_params, device).eval()
    calibrator = TwinCalibrator(twin_wfs, twin_dm, device)

    # 1) fit_pupil_to_reference strictly reduces reference-frame loss
    twin_wfs.BuildReferenceIntensity()
    init_ref_loss = ((bench_ref - twin_wfs.reference_intensity).abs() ** 2).sum().item()
    final_ref_loss = calibrator.fit_pupil_to_reference(
        bench_ref,
        twin_wfs.parameters(),
        lr=2e-2,
        n_iter=35,
        live_plot=False,
    )
    assert np.isfinite(final_ref_loss)
    assert final_ref_loss < init_ref_loss

    # 2) rough_calibrate_dm recovers the 90-degree DM mounting orientation
    calibrator.rough_calibrate_dm(bench_iMat, M2C)
    assert twin_dm.rotationAngle.item() == pytest.approx(90.0, abs=1e-3)
    assert twin_dm.flip_lr is False
    assert twin_dm.flip_tb is False

    # 3) fit_dm_and_offsets strictly reduces the 3-D iMat fitting loss
    mode_index = torch.arange(0, min(5, n_modes), device=device)
    with torch.no_grad():
        twin_wfs.BuildMask()
        twin_modes_init = twin_dm(M2C[:, mode_index].T)
        twin_wfs.BuildInteractionMatrix(twin_modes_init)
        init_imat_loss = ((bench_iMat[mode_index] - twin_wfs.iMat) ** 2).sum().item()

    final_imat_loss, orig_pos, trans_pos = calibrator.fit_dm_and_offsets(
        bench_iMat,
        M2C,
        mode_index,
        n_iter=20,
        lr_dm=2e-2,
        lr_wfs=5e-3,
        fit_static_offsets=False,
        batch_size=10,
        live_plot=False,
    )
    assert np.isfinite(final_imat_loss)
    assert final_imat_loss < init_imat_loss
    assert orig_pos.shape == trans_pos.shape

    # 4) rebuild_reconstruction_matrix & crosstalk_diagnostic
    calibrator.rebuild_reconstruction_matrix(M2C)
    cov = calibrator.crosstalk_diagnostic(bench_iMat)
    plt.close("all")
    assert cov.shape == (n_modes, n_modes)
    assert torch.isfinite(cov).all()

    # 5) calibrator.save() / calibrator.load() round-trip
    calibrator.save("SHBench", data_dir=str(tmp_path))
    fresh_wfs = ShackHartmannWFS(wfs_params, device)
    fresh_dm = DeformableMirror(wfs_params, tiny_dm_params, device)
    fresh_cal = TwinCalibrator(fresh_wfs, fresh_dm, device)
    fresh_cal.load("SHBench", data_dir=str(tmp_path))

    wfs_misreg_orig, _ = twin_wfs.GetMisreg()
    wfs_misreg_loaded, _ = fresh_wfs.GetMisreg()
    for key in wfs_misreg_orig:
        assert wfs_misreg_loaded[key] == pytest.approx(wfs_misreg_orig[key], abs=1e-4)
    assert torch.allclose(fresh_wfs.subapAberrations, twin_wfs.subapAberrations, atol=1e-12)

    dm_misreg_orig, _ = twin_dm.GetMisreg()
    dm_misreg_loaded, _ = fresh_dm.GetMisreg()
    assert dm_misreg_loaded["rotationAngle"] == pytest.approx(
        dm_misreg_orig["rotationAngle"], abs=1e-3
    )


# ---------------------------------------------------------------------------
# Runtime SetPupil attachment & differentiable MakeSpiderPupil -> SH-WFS
# ---------------------------------------------------------------------------

def test_set_pupil_refreshes_valid_subaps_reference_and_occluded_slopes(device):
    from AI4AO.Utils import MakeSpiderPupil

    params = {
        "Nres": 32,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 8,
        "nPixPerSubap": 6,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "lightThreshold": 0.5,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    n_valid_before = wfs.nValidSubap
    ref_before = wfs.reference_intensity.clone()

    spider_pupil = MakeSpiderPupil(
        32,
        device=device,
        D=8.0,
        central_obstruction=0.35,
        spider_angles=(0.0, 90.0, 180.0, 270.0),
        spider_widths=0.8,
    )
    wfs.SetPupil(spider_pupil)

    assert wfs.nValidSubap < n_valid_before
    assert wfs.reference_intensity.shape == (48, 48)
    assert float(wfs.reference_intensity.sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert not torch.allclose(wfs.reference_intensity, ref_before)

    # Occluded subapertures must output exact 0.0 px in ExtractSlopes(reference_intensity)
    ref_slopes = wfs.ExtractSlopes(wfs.reference_intensity)
    assert ref_slopes.shape == (2, 8, 8)
    assert torch.all(ref_slopes[:, ~wfs.valid_subaps] == 0.0)

    # Float64 preservation when attaching a float64 pupil (CPU; MPS does not support float64)
    f64_device = torch.device("cpu") if device.type == "mps" else device
    wfs_f64 = ShackHartmannWFS(params, f64_device).double().eval()
    wfs_f64.SetPupil(spider_pupil.to(f64_device).double())
    assert wfs_f64.pupil.dtype == torch.float64
    assert wfs_f64.reference_intensity.dtype == torch.float64


def test_set_pupil_flags_base_wfs_and_validation(
    tiny_sh_wfs_params, tiny_wfs_params, device
):
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.TorchPropagator import WFS
    from AI4AO.Utils import MakeSpiderPupil

    # update_valid_subaps=False preserves existing valid_subaps mask
    wfs = ShackHartmannWFS(
        tiny_sh_wfs_params(n_subap=4, n_pix_per_subap=6, n_res=16), device
    ).eval()
    orig_valid = wfs.valid_subaps.clone()
    sp16 = MakeSpiderPupil(
        16,
        device=device,
        D=1.0,
        central_obstruction=0.45,
        spider_angles=(0.0, 90.0, 180.0, 270.0),
        spider_widths=0.15,
    )
    wfs.SetPupil(sp16, update_valid_subaps=False)
    assert torch.equal(wfs.valid_subaps, orig_valid)

    # Explicit validSubaps override stays locked even when update_valid_subaps=True
    locked_mask = torch.zeros((4, 4), dtype=torch.bool, device=device)
    locked_mask[1:3, 1:3] = True
    wfs_locked = ShackHartmannWFS(
        tiny_sh_wfs_params(
            n_subap=4, n_pix_per_subap=6, n_res=16, validSubaps=locked_mask
        ),
        device,
    ).eval()
    wfs_locked.SetPupil(sp16, update_valid_subaps=True)
    assert torch.equal(wfs_locked.valid_subaps, locked_mask)

    # Base WFS, FocalPlaneWFS, and PyramidWFS SetPupil updates pupil, pupil_logical, PSF, reference
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS

    pyr_params = tiny_wfs_params()
    base_wfs = WFS(pyr_params, device)
    sp12 = MakeSpiderPupil(
        pyr_params["Nres"],
        device=device,
        D=1.0,
        central_obstruction=0.35,
        spider_angles=(45.0, 135.0, 225.0, 315.0),
        spider_widths=0.1,
    )
    base_wfs.SetPupil(sp12)
    assert torch.allclose(base_wfs.pupil, sp12)
    assert base_wfs.pupil_logical[0].numel() == int((sp12 > 0).sum().item())

    cam = FocalPlaneWFS(pyr_params, device).eval()
    psf_before = cam(torch.zeros(1, 12, 12, device=device))
    cam.SetPupil(sp12)
    assert torch.allclose(cam.pupil, sp12)
    psf_after = cam(torch.zeros(1, 12, 12, device=device))
    assert not torch.allclose(psf_before, psf_after)

    pyr_wfs = PyramidWFS(pyr_params, device).eval()
    ref_pyr_before = pyr_wfs.reference_intensity.clone()
    pyr_wfs.SetPupil(sp12)
    assert torch.allclose(pyr_wfs.pupil, sp12)
    assert not torch.allclose(pyr_wfs.reference_intensity, ref_pyr_before)

    # Invalid pupils raise ValueError on both ShackHartmannWFS and base WFS
    for sensor, n_res in [(wfs, 16), (base_wfs, 12)]:
        with pytest.raises(ValueError, match="2-D shape"):
            sensor.SetPupil(torch.ones(n_res + 1, n_res, device=device))
        with pytest.raises(ValueError, match="2-D shape"):
            sensor.SetPupil(torch.ones(1, n_res, n_res, device=device))
        with pytest.raises(ValueError, match="non-negative"):
            bad_neg = torch.ones(n_res, n_res, device=device)
            bad_neg[0, 0] = -0.1
            sensor.SetPupil(bad_neg)
        with pytest.raises(ValueError, match="positive total transmission"):
            sensor.SetPupil(torch.zeros(n_res, n_res, device=device))
        with pytest.raises(ValueError, match="finite"):
            bad_nan = torch.ones(n_res, n_res, device=device)
            bad_nan[0, 0] = float("nan")
            sensor.SetPupil(bad_nan)
        with pytest.raises(ValueError, match="real-valued"):
            sensor.SetPupil(torch.ones(n_res, n_res, device=device, dtype=torch.complex64))


@pytest.mark.parametrize("output_kind", ["frame", "slopes"])
def test_spider_pupil_through_shack_hartmann_gradcheck_float64(output_kind, device):
    from AI4AO.Utils import MakeSpiderPupil

    params = {
        "Nres": 8,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 2,
        "nPixPerSubap": 4,
        "sampling": 1.5,
        "spotCrosstalk": True,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).double().eval()

    opd_scale = 1e-7
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)
    ).requires_grad_()
    width = torch.tensor([0.35, 0.40], device=device, dtype=torch.float64, requires_grad=True)
    angle = torch.tensor([37.0, 143.0], device=device, dtype=torch.float64, requires_grad=True)

    def _pupil_fn(w, ang):
        return MakeSpiderPupil(
            8,
            device=device,
            D=8.0,
            D_sec=1.5,
            spider_angles=ang,
            spider_widths=w,
            grid_diameter=8.0,
            dtype=torch.float64,
        )

    if output_kind == "frame":
        fn = lambda o, w, ang: wfs(o * opd_scale, pupil=_pupil_fn(w, ang))
    else:
        fn = lambda o, w, ang: wfs.GetSlopes(o * opd_scale, pupil=_pupil_fn(w, ang))

    sample = fn(opd_units, width, angle)
    assert sample.dtype == torch.float64
    assert torch.isfinite(sample).all()

    assert torch.autograd.gradcheck(
        fn,
        (opd_units, width, angle),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_spider_occluded_subapertures_finite_gradients_through_shwfs(device):
    from AI4AO.Utils import MakeSpiderPupil

    params = {
        "Nres": 16,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 4,
        "nPixPerSubap": 4,
        "sampling": 1.5,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()

    opd = (50e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    # Thick diagonal spiders + large secondary completely occlude diagonal & central lenslets
    spider_widths = torch.tensor([2.4, 2.4, 2.4, 2.4], device=device, requires_grad=True)
    spider_angles = torch.tensor([45.0, 135.0, 225.0, 315.0], device=device, requires_grad=True)

    sp = MakeSpiderPupil(
        16,
        device=device,
        D=8.0,
        D_sec=4.2,
        spider_angles=spider_angles,
        spider_widths=spider_widths,
        tau=0.05,
        grid_diameter=8.0,
    )
    # Verify some subapertures are essentially dark/occluded
    subap_illum = sp.detach().view(4, 4, 4, 4).permute(0, 2, 1, 3).mean(dim=(-2, -1))
    assert (subap_illum < 1e-4).any()

    frame = wfs(opd, pupil=sp)
    slopes = wfs.GetSlopes(opd, pupil=sp)
    assert torch.isfinite(frame).all()
    assert torch.isfinite(slopes).all()

    loss = frame.pow(2).sum() + slopes.pow(2).sum()
    loss.backward()

    for name, tensor in [
        ("opd", opd),
        ("spider_widths", spider_widths),
        ("spider_angles", spider_angles),
    ]:
        assert tensor.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(tensor.grad).all(), f"{name} got non-finite gradient"
        assert not torch.allclose(tensor.grad, torch.zeros_like(tensor.grad)), f"{name} got zero grad"


# ---------------------------------------------------------------------------
# MFT propagator: wide-FoV auto-upsampling, weighted polychromatic, float32 & cache
# ---------------------------------------------------------------------------

def test_wide_fov_beyond_coarse_pupil_nyquist_no_grating_lobes(device):
    # Exact spec.md scenario:
    # Coarse pupil grid Nres = 16, nSubap = 4 (n_sub_px = 4 -> raw Nyquist = 4 lambda/d_sub),
    # nPixPerSubap = 12, sampling = 1.0 (FoV = 12 lambda/d_sub > 4),
    # pure linear +x tilt of +3.5 lambda/d_sub (+3.5 px, exceeding raw +-2 lambda/d_sub Nyquist).
    d_tel = 1.0
    n_subap = 4
    n_res = 16
    wl = 500e-9
    d_sub = d_tel / n_subap
    n_pix_per_subap = 12
    sampling = 1.0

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

    # +3.5 lambda / d_sub across each subaperture -> alpha = 3.5 * wl / d_sub
    alpha = 3.5 * wl / d_sub
    opd_tilt = _linear_x_tilt_opd(2, n_res, d_tel, alpha, device)

    with torch.no_grad():
        frame = wfs(opd_tilt)
        slopes = wfs.ExtractSlopes(frame)

    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = (sub_illum == 1.0) & wfs.valid_subaps
    assert interior.sum().item() == 4

    sx_int = slopes[:, 0, interior]
    sy_int = slopes[:, 1, interior]
    assert torch.allclose(sx_int, torch.full_like(sx_int, 3.5), atol=0.15)
    assert torch.allclose(sy_int, torch.zeros_like(sy_int), atol=1e-4)

    # No phantom grating-lobe peak on the negative-x side (cols 0..3 of each 12-px box)
    P = n_pix_per_subap
    boxes = frame.reshape(2, n_subap, P, n_subap, P).movedim(-3, -2)
    int_boxes = boxes[:, interior]  # (2, 4, 12, 12)
    assert float(int_boxes[..., :4].max().item()) < 0.05 * float(int_boxes.max().item())


def test_polychromatic_weighted_band_and_set_wavelength_validation(device):
    # Exact spec.md scenario:
    # wavelength = [550e-9, 700e-9, 850e-9], wavelengthWeights = [0.2, 0.5, 0.3],
    # useNoise = False -> wfs(opd) matches normalized 0.2 * I_0 + 0.5 * I_1 + 0.3 * I_2
    # within atol = 1e-6.
    wls = [550e-9, 700e-9, 850e-9]
    weights = [0.2, 0.5, 0.3]

    params = {
        "Nres": 24,
        "D": 1.0,
        "Wavelength": wls,
        "wavelengthWeights": weights,
        "nSubap": 6,
        "nPixPerSubap": 16,
        "sampling": 0.5,  # wide unvignetted FoV captures >99.9% spot flux at all wavelengths
        "spotCrosstalk": True,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    opd = 40e-9 * torch.randn(2, 24, 24, device=device)

    with torch.no_grad():
        frame_weighted = wfs(opd)
        per_channel = wfs.Propagator(opd, collapse_wvl=False)  # (2, 3, Npix, Npix)

    assert per_channel.shape == (2, 3, wfs.Npix, wfs.Npix)
    expected = (
        0.2 * per_channel[:, 0]
        + 0.5 * per_channel[:, 1]
        + 0.3 * per_channel[:, 2]
    )
    expected = expected / expected.sum(dim=(-2, -1), keepdim=True)
    atol = 2e-6 if device.type == "mps" else 1e-6
    assert torch.allclose(frame_weighted, expected, atol=atol)

    # SetWavelength updates wavelength + weights atomically and clears MFT cache
    wfs.SetWavelength([600e-9, 800e-9], weights=[0.25, 0.75])
    assert wfs.wavelength.numel() == 2
    assert torch.allclose(
        wfs.wavelength_weights.cpu(), torch.tensor([0.25, 0.75]), atol=1e-7
    )
    assert len(wfs._mft_kernel_cache) == 1  # rebuilt once inside RebuildMaskAndReference

    # Changing wavelength to a different length via property resets mismatched weights to None
    wfs.wavelength = [500e-9, 650e-9, 800e-9]
    assert wfs.wavelength_weights is None

    # Validation errors on invalid wavelengthWeights
    with pytest.raises(ValueError, match="length"):
        wfs.wavelength_weights = [0.5, 0.5]
    with pytest.raises(ValueError, match="non-negative"):
        wfs.wavelength_weights = [0.5, -0.1, 0.6]
    with pytest.raises(ValueError, match="positive total weight"):
        wfs.wavelength_weights = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="finite"):
        wfs.wavelength_weights = [0.5, float("nan"), 0.5]
    with pytest.raises(ValueError, match="real-valued"):
        wfs.wavelength_weights = torch.tensor([1.0 + 0j, 1.0, 1.0])


def test_mft_float32_native_oversample_and_kernel_cache(device):
    params = {
        "Nres": 32,
        "D": 1.0,
        "Wavelength": [600e-9, 800e-9],
        "nSubap": 4,
        "nPixPerSubap": 6,
        "sampling": 1.5,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    assert not hasattr(wfs, "_ResampleSubapSpots")

    # Pure float32 forward and backward (no float64 intermediates)
    opd = (50e-9 * torch.randn(2, 32, 32, device=device, dtype=torch.float32)).requires_grad_()
    frame = wfs(opd)
    assert frame.dtype == torch.float32
    assert torch.isfinite(frame).all()
    torch.var(frame, dim=(-2, -1)).sum().backward()
    assert opd.grad is not None
    assert opd.grad.dtype == torch.float32
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))

    # Kernel LRU caches hit on repeated calls and clear on wavelength change
    assert len(wfs._nyquist_mft_cache) == 1
    assert len(wfs._mft_kernel_cache) == 1
    cached_key, cached_entry = next(iter(wfs._mft_kernel_cache.items()))
    with torch.no_grad():
        _ = wfs(opd.detach())
    assert len(wfs._mft_kernel_cache) == 1
    assert wfs._mft_kernel_cache[cached_key] is cached_entry

    wfs.wavelength = [550e-9, 750e-9]
    assert cached_key not in wfs._mft_kernel_cache

    # Removed mftOversample key is rejected cleanly
    assert not hasattr(wfs, "mftOversample")
    with pytest.raises(ValueError, match="mftOversample"):
        ShackHartmannWFS(dict(params, mftOversample=4), device)


# ---------------------------------------------------------------------------
# Angular FoV / sky pixel-scale API, runtime setters, and full float64 gradcheck
# ---------------------------------------------------------------------------

def test_fov_and_pixel_scale_equivalent_configs_and_runtime_setter(device):
    # Exact spec.md scenario:
    # D = 8.0 m, nSubap = 16 (d_sub = 0.5 m), Wavelength = 700e-9 m, nPixPerSubap = 8
    d_tel = 8.0
    n_subap = 16
    d_sub = d_tel / n_subap
    wl = 700e-9
    n_pix_per_subap = 8
    n_res = 128
    rad2arcsec = 180.0 * 3600.0 / math.pi

    pixel_scale_arcsec = 0.5 * (wl / d_sub) * rad2arcsec
    subap_fov_arcsec = n_pix_per_subap * pixel_scale_arcsec
    f_lenslet = 20.0
    pixel_size = f_lenslet * (0.5 * wl / d_sub)

    base = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": wl,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "centralObstruction": 0.0,
        "useNoise": False,
    }

    wfs_sampling = ShackHartmannWFS(dict(base, sampling=2.0), device).eval()
    wfs_fov = ShackHartmannWFS(dict(base, subapFoV=4.0), device).eval()
    wfs_ps = ShackHartmannWFS(dict(base, pixelScale=pixel_scale_arcsec), device).eval()
    wfs_fov_as = ShackHartmannWFS(
        dict(base, subapFoV_arcsec=subap_fov_arcsec), device
    ).eval()
    wfs_phys = ShackHartmannWFS(
        dict(base, f_lenslet=f_lenslet, pixelSize=pixel_size), device
    ).eval()

    all_wfs = [wfs_sampling, wfs_fov, wfs_ps, wfs_fov_as, wfs_phys]
    for w in all_wfs:
        assert w.sampling == pytest.approx(2.0, rel=1e-6)
        assert w.subapFoV == pytest.approx(4.0, rel=1e-6)
        assert w.pixelScale == pytest.approx(pixel_scale_arcsec, rel=1e-6)
        assert w.subapFoV_arcsec == pytest.approx(subap_fov_arcsec, rel=1e-6)

    opd = 60e-9 * torch.randn(2, n_res, n_res, device=device)
    with torch.no_grad():
        ref_frame = wfs_sampling(opd)
        ref_slopes = wfs_sampling.ExtractSlopes(ref_frame)
        for w in all_wfs[1:]:
            frame = w(opd)
            slopes = w.ExtractSlopes(frame)
            assert torch.allclose(frame, ref_frame, atol=1e-6)
            assert torch.allclose(slopes, ref_slopes, atol=1e-6)

    # Pure linear +x tilt of 0.3 lambda/d_sub (well inside the 4 lambda/d_sub box)
    # -> +0.6 px at sampling=2.0, +0.3 px at sampling=1.0
    alpha = 0.3 * wl / d_sub
    opd_tilt = _linear_x_tilt_opd(1, n_res, d_tel, alpha, device)
    sub_illum = (
        wfs_fov.pupil.float()
        .view(n_subap, wfs_fov.n_sub_px, n_subap, wfs_fov.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = (sub_illum == 1.0) & wfs_fov.valid_subaps
    assert interior.sum().item() > 0

    n_params_before = sum(p.numel() for p in wfs_fov.parameters())
    with torch.no_grad():
        slopes_narrow = wfs_fov.GetSlopes(opd_tilt)

    # Double angular FoV at runtime via SetSubapFoV(8.0) -> sampling = 1.0
    wfs_fov.SetSubapFoV(8.0)
    assert wfs_fov.sampling == pytest.approx(1.0, rel=1e-6)
    assert wfs_fov.subapFoV == pytest.approx(8.0, rel=1e-6)
    assert wfs_fov.reference_intensity is not None
    assert torch.allclose(
        wfs_fov.reference_intensity.sum(),
        torch.tensor(1.0, device=device),
        atol=1e-5,
    )
    assert sum(p.numel() for p in wfs_fov.parameters()) == n_params_before

    with torch.no_grad():
        slopes_wide = wfs_fov.GetSlopes(opd_tilt)

    ratio = slopes_wide[:, 0, interior] / slopes_narrow[:, 0, interior]
    assert torch.allclose(ratio, torch.full_like(ratio, 0.5), rtol=0.05)

    # Property setters mirror runtime methods without adding nn.Parameters
    wfs_fov.subapFoV = 4.0
    assert wfs_fov.sampling == pytest.approx(2.0, rel=1e-6)
    wfs_fov.pixelScale = pixel_scale_arcsec * 2.0
    assert wfs_fov.sampling == pytest.approx(1.0, rel=1e-6)
    wfs_fov.subapFoV_arcsec = subap_fov_arcsec
    assert wfs_fov.sampling == pytest.approx(2.0, rel=1e-6)
    wfs_fov.SetSampling(1.5)
    assert wfs_fov.sampling == pytest.approx(1.5, rel=1e-6)
    assert wfs_fov._pixel_scale_rad is None
    assert sum(p.numel() for p in wfs_fov.parameters()) == n_params_before


def test_pixel_scale_sky_invariance_validation_and_calibration_roundtrip(
    device, tmp_path
):
    d_tel = 8.0
    n_subap = 8
    d_sub = d_tel / n_subap
    n_pix_per_subap = 8
    n_res = 32
    ps_arcsec = 0.57
    rad2arcsec = 180.0 * 3600.0 / math.pi

    params = {
        "Nres": n_res,
        "D": d_tel,
        "Wavelength": 700e-9,
        "nSubap": n_subap,
        "nPixPerSubap": n_pix_per_subap,
        "pixelScale": ps_arcsec,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    s_700 = wfs.sampling
    assert wfs.pixelScale == pytest.approx(ps_arcsec, rel=1e-6)
    assert wfs.subapFoV_arcsec == pytest.approx(n_pix_per_subap * ps_arcsec, rel=1e-6)

    # Pure sky-angle tilt of 0.57 arcsec (+1.0 px regardless of wavelength)
    alpha_rad = ps_arcsec / rad2arcsec
    opd_tilt = _linear_x_tilt_opd(1, n_res, d_tel, alpha_rad, device)
    with torch.no_grad():
        slopes_700 = wfs.GetSlopes(opd_tilt)

    # Shift wavelength by 1.5x: pixelScale & subapFoV_arcsec stay invariant,
    # sampling scales by 1.5x, subapFoV (lambda/d_sub) scales by 1/1.5, and
    # physical sky tilt keeps the exact same detector pixel centroid shift.
    wfs.wavelength = 1050e-9
    assert wfs.pixelScale == pytest.approx(ps_arcsec, rel=1e-6)
    assert wfs.subapFoV_arcsec == pytest.approx(n_pix_per_subap * ps_arcsec, rel=1e-6)
    assert wfs.sampling == pytest.approx(s_700 * 1.5, rel=1e-6)
    assert wfs.subapFoV == pytest.approx(n_pix_per_subap / (s_700 * 1.5), rel=1e-6)

    with torch.no_grad():
        slopes_1050 = wfs.GetSlopes(opd_tilt)

    sub_illum = (
        wfs.pupil.float()
        .view(n_subap, wfs.n_sub_px, n_subap, wfs.n_sub_px)
        .permute(0, 2, 1, 3)
        .mean(dim=(-2, -1))
    )
    interior = (sub_illum == 1.0) & wfs.valid_subaps
    assert torch.allclose(slopes_1050[:, 0, interior], slopes_700[:, 0, interior], atol=0.05)

    # Polychromatic SetWavelength preserves fixed sky pixelScale
    wfs.SetWavelength([550e-9, 850e-9], weights=[0.4, 0.6])
    assert wfs.pixelScale == pytest.approx(ps_arcsec, rel=1e-6)
    assert wfs.sampling == pytest.approx(s_700, rel=1e-6)

    # Calibration Save/Load round-trip preserves pixelScale_rad and sampling
    wfs.ApplyMisreg({"rotationAngle": 2.5, "shiftX": 0.4, "shiftY": -0.3})
    cal_path = tmp_path / "sh_fov_cal.pt"
    wfs.SaveCalibration(str(cal_path))

    wfs_other = ShackHartmannWFS(
        {
            "Nres": n_res,
            "D": d_tel,
            "Wavelength": [550e-9, 850e-9],
            "wavelengthWeights": [0.4, 0.6],
            "nSubap": n_subap,
            "nPixPerSubap": n_pix_per_subap,
            "sampling": 2.0,
            "centralObstruction": 0.0,
            "useNoise": False,
        },
        device,
    ).eval()
    wfs_other.LoadCalibration(str(cal_path))
    assert not hasattr(wfs_other, "mftOversample")
    assert wfs_other.pixelScale == pytest.approx(ps_arcsec, rel=1e-6)
    assert wfs_other.sampling == pytest.approx(wfs.sampling, rel=1e-6)
    opd_probe = 50e-9 * torch.randn(1, n_res, n_res, device=device)
    with torch.no_grad():
        assert torch.allclose(wfs(opd_probe), wfs_other(opd_probe), atol=1e-6)

    # Round-trip when anchored in dimensionless sampling mode (_pixel_scale_rad is None)
    wfs.SetSubapFoV(5.0)
    cal_path_fov = tmp_path / "sh_fov_dimless.pt"
    wfs.SaveCalibration(str(cal_path_fov))
    wfs_other.LoadCalibration(str(cal_path_fov))
    assert wfs_other._pixel_scale_rad is None
    assert wfs_other.subapFoV == pytest.approx(5.0, rel=1e-6)

    # Mutual-exclusivity and validation errors
    base_no_scale = {
        "Nres": 16,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": 4,
        "nPixPerSubap": 4,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    with pytest.raises(ValueError, match="WFSParams must specify one of"):
        ShackHartmannWFS(base_no_scale, device)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ShackHartmannWFS(dict(base_no_scale, sampling=2.0, subapFoV=4.0), device)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ShackHartmannWFS(
            dict(base_no_scale, pixelScale=0.5, subapFoV_arcsec=2.0), device
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        ShackHartmannWFS(
            dict(base_no_scale, subapFoV=4.0, f_lenslet=0.02, pixelSize=50e-6), device
        )
    with pytest.raises(ValueError, match="f_lenslet.*pixelSize.*together"):
        ShackHartmannWFS(dict(base_no_scale, f_lenslet=0.02), device)

    for bad_val in (0.0, -1.0, float("nan"), float("inf"), True, 1.0 + 1j):
        with pytest.raises(ValueError):
            wfs.SetSubapFoV(bad_val)
        with pytest.raises(ValueError):
            wfs.SetPixelScale(bad_val)
        with pytest.raises(ValueError):
            wfs.SetSubapFoVArcsec(bad_val)
        with pytest.raises(ValueError):
            wfs.SetSampling(bad_val)
    with pytest.raises(ValueError, match="scalar"):
        wfs.SetSubapFoV(torch.tensor([2.0, 3.0], device=device))


@pytest.mark.parametrize("init_fov", [2.0, 5.2])
@pytest.mark.parametrize("mode", ["frame", "slopes"])
def test_mft_gradcheck_opd_wavelength_weights_subap_fov_float64(
    mode, init_fov, device
):
    # Exact spec.md scenario (plus wide-FoV init_fov=5.2 exercising _get_upsample_matrices):
    # float64 gradcheck across (opd, wavelength, wavelengthWeights, subapFoV)
    # on both wfs(opd) and wfs.GetSlopes(opd).
    params = {
        "Nres": 8,
        "D": 1.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.35, 0.65],
        "nSubap": 2,
        "nPixPerSubap": 4,
        "subapFoV": init_fov,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).double().eval()

    opd_scale = 1e-7
    wl_scale = 1e-6
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)
    ).requires_grad_()
    wl_um = torch.tensor(
        [0.55, 0.75], device=device, dtype=torch.float64, requires_grad=True
    )
    weights = torch.tensor(
        [0.35, 0.65], device=device, dtype=torch.float64, requires_grad=True
    )
    subap_fov = torch.tensor(
        init_fov, device=device, dtype=torch.float64, requires_grad=True
    )

    def fn(opd_u, wl_u, w, fov):
        wfs.SetWavelength(wl_u * wl_scale, weights=w)
        wfs.SetSubapFoV(fov)
        if mode == "frame":
            return wfs(opd_u * opd_scale)
        return wfs.GetSlopes(opd_u * opd_scale)

    out = fn(opd_units, wl_um, weights, subap_fov)
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()

    assert torch.autograd.gradcheck(
        fn,
        (opd_units, wl_um, weights, subap_fov),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("mode", ["frame", "slopes"])
def test_mft_gradcheck_pixel_scale_float64(mode, device):
    params = {
        "Nres": 8,
        "D": 1.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.35, 0.65],
        "nSubap": 2,
        "nPixPerSubap": 4,
        "pixelScale": 0.15,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).double().eval()

    opd_scale = 1e-7
    wl_scale = 1e-6
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=device, dtype=torch.float64)
    ).requires_grad_()
    wl_um = torch.tensor(
        [0.55, 0.75], device=device, dtype=torch.float64, requires_grad=True
    )
    weights = torch.tensor(
        [0.35, 0.65], device=device, dtype=torch.float64, requires_grad=True
    )
    pixel_scale = torch.tensor(
        0.15, device=device, dtype=torch.float64, requires_grad=True
    )

    def fn(opd_u, wl_u, w, ps):
        wfs.SetWavelength(wl_u * wl_scale, weights=w)
        wfs.SetPixelScale(ps)
        if mode == "frame":
            return wfs(opd_u * opd_scale)
        return wfs.GetSlopes(opd_u * opd_scale)

    out = fn(opd_units, wl_um, weights, pixel_scale)
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()

    assert torch.autograd.gradcheck(
        fn,
        (opd_units, wl_um, weights, pixel_scale),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_spidered_pupil_finite_gradients_opd_wl_weights_fov_pixel_scale(device):
    from AI4AO.Utils import MakeSpiderPupil

    params = {
        "Nres": 16,
        "D": 8.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.35, 0.65],
        "nSubap": 4,
        "nPixPerSubap": 4,
        "subapFoV": 3.5,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()

    for scale_mode in ("subapFoV", "pixelScale"):
        opd = (60e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
        wl = torch.tensor([550e-9, 750e-9], device=device, requires_grad=True)
        weights = torch.tensor([0.35, 0.65], device=device, requires_grad=True)
        spider_widths = torch.tensor(
            [2.4, 2.4, 2.4, 2.4], device=device, requires_grad=True
        )
        spider_angles = torch.tensor(
            [45.0, 135.0, 225.0, 315.0], device=device, requires_grad=True
        )

        wfs.SetWavelength(wl, weights=weights)
        if scale_mode == "subapFoV":
            scale_t = torch.tensor(3.5, device=device, requires_grad=True)
            wfs.SetSubapFoV(scale_t)
        else:
            scale_t = torch.tensor(0.25, device=device, requires_grad=True)
            wfs.SetPixelScale(scale_t)

        sp = MakeSpiderPupil(
            16,
            device=device,
            D=8.0,
            D_sec=4.2,
            spider_angles=spider_angles,
            spider_widths=spider_widths,
            tau=0.05,
            grid_diameter=8.0,
        )
        subap_illum = sp.detach().view(4, 4, 4, 4).permute(0, 2, 1, 3).mean(dim=(-2, -1))
        assert (subap_illum < 1e-4).any()

        frame = wfs(opd, pupil=sp)
        slopes = wfs.GetSlopes(opd, pupil=sp)
        assert torch.isfinite(frame).all()
        assert torch.isfinite(slopes).all()

        loss = frame.pow(2).sum() + slopes.pow(2).sum()
        loss.backward()

        for name, tensor in [
            ("opd", opd),
            ("wavelength", wl),
            ("wavelengthWeights", weights),
            (scale_mode, scale_t),
            ("spider_widths", spider_widths),
            ("spider_angles", spider_angles),
        ]:
            assert tensor.grad is not None, f"{name} got no gradient ({scale_mode})"
            assert torch.isfinite(tensor.grad).all(), f"{name} got non-finite grad ({scale_mode})"
            assert not torch.allclose(
                tensor.grad, torch.zeros_like(tensor.grad)
            ), f"{name} got zero grad ({scale_mode})"


# ---------------------------------------------------------------------------
# Exact 4-GEMM Dirichlet MFT: analytical trigonometric integral, chunking, gradcheck
# ---------------------------------------------------------------------------

def _exact_trigonometric_shwfs_reference_f64(wfs_f64, opd_f64):
    """Independent float64 analytical reference for ShackHartmannWFS at zero
    MLA-to-detector misregistration and Npix == N_mla: directly integrates the
    continuous 2-D band-limited trigonometric polynomial
    I(u_y, u_x) = |(1 / n_eff^2) sum_{p,q} u_sub[p,q] exp(-2*pi*i (x_p u_y + x_q u_x))|^2
    analytically over each detector pixel's exact angular bounds
    [u_m - 1/(2*s), u_m + 1/(2*s)] via pairwise harmonic integrals (without any
    2*n_eff Nyquist grid or Dirichlet matrix G)."""
    from AI4AO.Utils import CenterCrop

    B = opd_f64.shape[0]
    n_sub = wfs_f64.nSubap
    n_px = wfs_f64.n_sub_px
    P = wfs_f64.nPixPerSubap
    M = (2 * P - (P % 2)) if wfs_f64.spotCrosstalk else P
    wl = float(wfs_f64.wavelength.detach().cpu().item())
    s = float(wfs_f64.sampling)
    n_eff = n_px if (M / s <= n_px) else (math.ceil(M / s) + 2)

    # Match ShackHartmannWFS's single-power pupil amplitude, mask-edge extrapolation, & slicing
    amp = (
        wfs_f64.pupil.to(dtype=torch.float64)
        .view(1, 1, wfs_f64.Nres, wfs_f64.Nres)
        .expand(B, 1, -1, -1)
    )
    opd_4d = opd_f64.view(B, 1, wfs_f64.Nres, wfs_f64.Nres)
    if (wfs_f64.Nres % n_sub != 0) or (n_eff > n_px):
        opd_4d = wfs_f64._extrapolate_opd_mask_edges(opd_4d, amp)

    opd_sub = opd_4d.view(B, 1, n_sub, n_px, n_sub, n_px).permute(0, 1, 2, 4, 3, 5)
    amp_sub = amp.view(B, 1, n_sub, n_px, n_sub, n_px).permute(0, 1, 2, 4, 3, 5)
    if n_eff > n_px:
        L_opd, L_amp = wfs_f64._get_upsample_matrices(n_eff, opd_f64.device, torch.float64)
        opd_sub = L_opd @ opd_sub @ L_opd.transpose(-1, -2)
        amp_sub = L_amp @ amp_sub @ L_amp.transpose(-1, -2)

    phase_sub = (2.0 * math.pi / wl) * opd_sub
    u_sub = torch.complex(amp_sub * torch.cos(phase_sub), amp_sub * torch.sin(phase_sub))

    # Pairwise frequency differences (p - p') / n_eff
    p = torch.arange(n_eff, device=opd_f64.device, dtype=torch.float64)
    dp = (p.view(n_eff, 1) - p.view(1, n_eff)) / float(n_eff)
    du = 1.0 / s
    u_m = (
        torch.arange(M, device=opd_f64.device, dtype=torch.float64) - (M - 1) / 2.0
    ) / s
    E = (
        (du * torch.sinc(dp.unsqueeze(0) * du)).to(dtype=torch.complex128)
        * torch.exp(-2j * math.pi * dp.unsqueeze(0) * u_m.view(M, 1, 1))
    )  # (M, n_eff, n_eff)

    spots = torch.empty((B, 1, n_sub, n_sub, M, M), device=opd_f64.device, dtype=torch.float64)
    for b in range(B):
        for iy in range(n_sub):
            for ix in range(n_sub):
                U = u_sub[b, 0, iy, ix]
                val = (
                    torch.einsum("pq,rs,mpr,nqs->mn", U, U.conj(), E, E).real
                    / (float(n_eff) ** 4)
                )
                spots[b, 0, iy, ix] = val.clamp_min(0.0)

    if not wfs_f64.spotCrosstalk:
        mla = spots.permute(0, 1, 2, 4, 3, 5).reshape(B, n_sub * P, n_sub * P)
    else:
        half_pad = (M - P) // 2
        canvas_size = n_sub * P + 2 * half_pad
        canvas = torch.zeros((B, canvas_size, canvas_size), device=opd_f64.device, dtype=torch.float64)
        for iy in range(n_sub):
            for ix in range(n_sub):
                y0, x0 = iy * P, ix * P
                canvas[:, y0 : y0 + M, x0 : x0 + M] += spots[:, 0, iy, ix]
        mla = CenterCrop(canvas, n_sub * P)

    return mla / mla.sum(dim=(-2, -1), keepdim=True)


@pytest.mark.parametrize("spot_crosstalk", [False, True])
@pytest.mark.parametrize("sampling", [1.023, 0.35])
def test_dirichlet_mft_matches_exact_analytical_fourier_integral(
    sampling, spot_crosstalk, device
):
    """Exact spec.md scenario: float64 (atol = 1e-12) and float32 (atol = 1e-6)
    ShackHartmannWFS (Nres=16, nSubap=2, nPixPerSubap=7, D=8.0 m, Wavelength=700e-9 m)
    matches the exact continuous trigonometric-polynomial pixel integral at both
    Nyquist-scale (sampling=1.023) and wide-FoV (sampling=0.35), with all entries >= 0."""
    gc_device = torch.device("cpu") if device.type == "mps" else device
    params = {
        "Nres": 16,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 2,
        "nPixPerSubap": 7,
        "sampling": sampling,
        "spotCrosstalk": spot_crosstalk,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    torch.manual_seed(17)
    opd64 = 50e-9 * torch.randn(2, 16, 16, device=gc_device, dtype=torch.float64)

    wfs64 = ShackHartmannWFS(params, gc_device).double().eval()
    with torch.no_grad():
        frame64 = wfs64(opd64)
        ref64 = _exact_trigonometric_shwfs_reference_f64(wfs64, opd64)

    assert frame64.dtype == torch.float64
    assert torch.all(frame64 >= 0.0)
    torch.testing.assert_close(frame64, ref64, rtol=0.0, atol=1e-12)

    wfs32 = ShackHartmannWFS(params, device).eval()
    opd32 = opd64.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        frame32 = wfs32(opd32)
    assert frame32.dtype == torch.float32
    assert torch.all(frame32 >= 0.0)
    torch.testing.assert_close(
        frame32.cpu(), ref64.cpu().to(dtype=torch.float32), rtol=0.0, atol=1e-6
    )


@pytest.mark.parametrize("spot_crosstalk", [False, True])
def test_subaperture_chunking_matches_unchunked_forward_and_autograd(
    spot_crosstalk, device
):
    """Forcing multi-chunk subaperture MFT execution (_max_mft_workspace_bytes = 1,
    1 tile per chunk) produces identical detector frames and gradients to
    single-chunk execution within atol = 1e-6, and bounds wide-FoV multi-tile runs."""
    params = {
        "Nres": 16,
        "D": 8.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.4, 0.6],
        "nSubap": 4,
        "nPixPerSubap": 6,
        "subapFoV": 6.5,
        "spotCrosstalk": spot_crosstalk,
        "centralObstruction": 0.25,
        "useNoise": False,
    }
    wfs_single = ShackHartmannWFS(params, device).eval()
    wfs_chunked = ShackHartmannWFS(params, device).eval()
    wfs_single._max_mft_workspace_bytes = 1024 * 1024 * 1024  # single chunk (16 tiles)
    wfs_chunked._max_mft_workspace_bytes = 1  # 1 tile per chunk (16 chunks)

    torch.manual_seed(23)
    opd_units_base = 0.5 * torch.randn(2, 16, 16, device=device)
    loss_weights = torch.randn(2, wfs_single.Npix, wfs_single.Npix, device=device)

    def _run(wfs_inst):
        # Parameterize OPD in 100 nm units and wavelength in um so O(1) inputs
        # yield O(1) gradients (raw 1/m gradients are ~1e7 x larger in float32).
        opd_u = opd_units_base.clone().requires_grad_(True)
        wl_u = torch.tensor([0.55, 0.75], device=device, requires_grad=True)
        w = torch.tensor([0.4, 0.6], device=device, requires_grad=True)
        fov = torch.tensor(6.5, device=device, requires_grad=True)
        wfs_inst.SetWavelength(wl_u * 1e-6, weights=w)
        wfs_inst.SetSubapFoV(fov)
        frame = wfs_inst(opd_u * 1e-7)
        (frame * loss_weights).sum().backward()
        return frame.detach(), opd_u.grad, wl_u.grad, w.grad, fov.grad

    f_s, g_opd_s, g_wl_s, g_w_s, g_fov_s = _run(wfs_single)
    f_c, g_opd_c, g_wl_c, g_w_c, g_fov_c = _run(wfs_chunked)

    assert torch.all(f_c >= 0.0)
    torch.testing.assert_close(f_c, f_s, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(g_opd_c, g_opd_s, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(g_wl_c, g_wl_s, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(g_w_c, g_w_s, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(g_fov_c, g_fov_s, rtol=0.0, atol=1e-6)

    # Also verify raw meter-unit opd.grad parity in float64 (atol = 1e-6 in 1/m units)
    gc_device = torch.device("cpu") if device.type == "mps" else device
    wfs_s64 = ShackHartmannWFS(params, gc_device).double().eval()
    wfs_c64 = ShackHartmannWFS(params, gc_device).double().eval()
    wfs_s64._max_mft_workspace_bytes = 1024 * 1024 * 1024
    wfs_c64._max_mft_workspace_bytes = 1
    opd_m_s = (opd_units_base.to(gc_device, torch.float64) * 1e-7).requires_grad_(True)
    opd_m_c = opd_m_s.detach().clone().requires_grad_(True)
    lw64 = loss_weights.to(gc_device, torch.float64)
    (wfs_s64(opd_m_s) * lw64).sum().backward()
    (wfs_c64(opd_m_c) * lw64).sum().backward()
    torch.testing.assert_close(opd_m_c.grad, opd_m_s.grad, rtol=0.0, atol=1e-6)

    # Wide-FoV multi-subaperture chunked smoke check (16x16 = 256 subaps, n_eff = 34)
    wide_params = {
        "Nres": 64,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 16,
        "nPixPerSubap": 8,
        "sampling": 0.25,
        "centralObstruction": 0.3,
        "useNoise": False,
    }
    wfs_wide = ShackHartmannWFS(wide_params, device).eval()
    wfs_wide._max_mft_workspace_bytes = 512 * 1024  # forces multiple chunks across 256 tiles
    opd_wide = (60e-9 * torch.randn(1, 64, 64, device=device)).requires_grad_()
    frame_wide = wfs_wide(opd_wide)
    assert frame_wide.shape == (1, 128, 128)
    assert torch.all(frame_wide >= 0.0)
    assert torch.allclose(frame_wide.sum(), torch.tensor(1.0, device=device), atol=1e-5)
    frame_wide.pow(2).sum().backward()
    assert opd_wide.grad is not None and torch.isfinite(opd_wide.grad).all()

    # 68x68 ELT-scale wide-FoV chunked forward check (n_tiles = 4624, n_eff = 144)
    if not spot_crosstalk:
        elt_params = {
            "Nres": 272,
            "D": 39.0,
            "Wavelength": 589e-9,
            "nSubap": 68,
            "nPixPerSubap": 12,
            "spotCrosstalk": True,
            "sampling": 0.17,
            "centralObstruction": 0.3,
            "useNoise": False,
        }
        with torch.no_grad():
            wfs_elt = ShackHartmannWFS(elt_params, device).eval()
            opd_elt = 100e-9 * torch.randn(1, 272, 272, device=device)
            frame_elt = wfs_elt(opd_elt)
        assert frame_elt.shape == (1, 816, 816)
        assert torch.isfinite(frame_elt).all() and torch.all(frame_elt >= 0.0)
        assert torch.allclose(
            frame_elt.sum(), torch.tensor(1.0, device=device), atol=1e-5
        )


@pytest.mark.parametrize("scale_kind", ["subapFoV", "pixelScale"])
@pytest.mark.parametrize("mode", ["frame", "slopes"])
def test_dirichlet_mft_joint_gradcheck_with_pupil_and_single_pixel_subap_float64(
    mode, scale_kind, device
):
    """Joint float64/complex128 gradcheck across (opd, pupil, wavelength,
    wavelengthWeights, subapFoV/pixelScale), plus n_eff == 1 edge case."""
    from AI4AO.Utils import MakeSpiderPupil

    gc_device = torch.device("cpu") if device.type == "mps" else device
    base = {
        "Nres": 8,
        "D": 8.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.35, 0.65],
        "nSubap": 2,
        "nPixPerSubap": 4,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    if scale_kind == "subapFoV":
        params = dict(base, subapFoV=3.2)
        scale_init = 3.2
    else:
        params = dict(base, pixelScale=0.04)
        scale_init = 0.04

    wfs = ShackHartmannWFS(params, gc_device).double().eval()
    spider = MakeSpiderPupil(
        8,
        device=gc_device,
        D=8.0,
        D_sec=2.0,
        spider_angles=(40.0, 130.0),
        spider_widths=0.45,
        dtype=torch.float64,
    )
    wfs.SetPupil(spider)

    torch.manual_seed(31)
    opd_scale = 1e-7
    wl_scale = 1e-6
    opd_units = (
        0.4 * torch.randn(1, 8, 8, device=gc_device, dtype=torch.float64)
    ).requires_grad_()
    log_amp = (
        0.05 * torch.randn(8, 8, device=gc_device, dtype=torch.float64)
    ).requires_grad_()
    wl_um = torch.tensor(
        [0.55, 0.75], device=gc_device, dtype=torch.float64, requires_grad=True
    )
    weights = torch.tensor(
        [0.35, 0.65], device=gc_device, dtype=torch.float64, requires_grad=True
    )
    scale_param = torch.tensor(
        scale_init, device=gc_device, dtype=torch.float64, requires_grad=True
    )

    def _fn(opd_u, la, wl_u, w, sc):
        wfs.SetWavelength(wl_u * wl_scale, weights=w)
        if scale_kind == "subapFoV":
            wfs.SetSubapFoV(sc)
        else:
            wfs.SetPixelScale(sc)
        ext_pupil = torch.exp(la)
        if mode == "frame":
            return wfs(opd_u * opd_scale, pupil=ext_pupil)
        return wfs.GetSlopes(opd_u * opd_scale, pupil=ext_pupil)

    assert torch.autograd.gradcheck(
        _fn,
        (opd_units, log_amp, wl_um, weights, scale_param),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # Edge case n_eff == 1 (Nres = 2, nSubap = 2 -> n_sub_px = 1, sampling = 4.0 -> M/s = 1 <= 1)
    if mode == "frame" and scale_kind == "subapFoV":
        wfs_n1 = ShackHartmannWFS(
            {
                "Nres": 2,
                "D": 1.0,
                "Wavelength": 600e-9,
                "nSubap": 2,
                "nPixPerSubap": 4,
                "sampling": 4.0,
                "centralObstruction": 0.0,
                "useNoise": False,
            },
            gc_device,
        ).double().eval()
        assert wfs_n1.n_sub_px == 1
        opd_n1 = (0.3 * torch.randn(1, 2, 2, device=gc_device, dtype=torch.float64)).requires_grad_()
        out_n1 = wfs_n1(opd_n1 * 1e-7)
        assert torch.all(out_n1 >= 0.0) and torch.allclose(
            out_n1.sum(), torch.tensor(1.0, device=gc_device, dtype=torch.float64)
        )
        assert torch.autograd.gradcheck(
            lambda x: wfs_n1(x * 1e-7),
            (opd_n1,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


# ---------------------------------------------------------------------------
# Group 4: Single-power smooth pupil, 8-connected mask-edge OPD extrapolation,
# detectorBinning, AddCompanions, and CalibrationConfig round-trips
# ---------------------------------------------------------------------------

def test_set_pupil_single_power_smooth_spider_and_dataset_batch_parity(
    tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """SetPupil with a smooth MakeSpiderPupil A applies A once when pupil=None
    (matching self.pupil=ones evaluated at pupil=A within atol=1e-6 across
    forward, reference_intensity, and BuildInteractionMatrix), zeroes occluded
    subapertures, and matches dataset batch['pupil'] propagation."""
    from AI4AO.InfinitePhaseScreen import InfinitePhaseScreen
    from AI4AO.PhaseDataset import PhaseDataset
    from AI4AO.Utils import MakeSpiderPupil

    Nres = 32
    params = {
        "Nres": Nres,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 8,
        "nPixPerSubap": 6,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "lightThreshold": 0.5,
        "useNoise": False,
        "Nphotons": [5.0, 5.0],
        "RON": [1.0, 1.0],
    }
    A = MakeSpiderPupil(
        Nres,
        device=device,
        D=8.0,
        D_sec=3.2,
        spider_angles=(45.0, 135.0, 225.0, 315.0),
        spider_widths=0.4,
    )
    assert ((A > 0) & (A < 1)).any()

    wfs = ShackHartmannWFS(params, device).eval()
    n_valid_open = wfs.nValidSubap
    wfs.SetPupil(A)
    assert wfs.nValidSubap < n_valid_open

    wfs_ones = ShackHartmannWFS(params, device).eval()
    wfs_ones.SetPupil(torch.ones(Nres, Nres, device=device), update_valid_subaps=False)

    zeros = torch.zeros(1, Nres, Nres, device=device)
    with torch.no_grad():
        f_single = wfs(zeros)
        f_ext = wfs_ones(zeros, pupil=A)
        f_squared = wfs(zeros, pupil=A)
    torch.testing.assert_close(wfs.reference_intensity, f_single[0], rtol=0.0, atol=1e-6)
    torch.testing.assert_close(f_single, f_ext, rtol=0.0, atol=1e-6)
    assert not torch.allclose(f_single, f_squared, atol=1e-5)

    ref_slopes = wfs.ExtractSlopes(wfs.reference_intensity)
    assert torch.all(ref_slopes[:, ~wfs.valid_subaps] == 0.0)

    _, modes = Zernike(A > 0, j=4)
    modes = modes * 1e-8
    wfs.BuildInteractionMatrix(modes, pupil=None)
    wfs_ones.BuildInteractionMatrix(modes, pupil=A)
    torch.testing.assert_close(wfs.iMat, wfs_ones.iMat, rtol=0.0, atol=1e-6)

    atmos_params = dict(tiny_atmos_params, Scintillation=False)
    for ds_cls in (PhaseDataset, InfinitePhaseScreen):
        ds = ds_cls(params, atmos_params, tiny_loop_params, tiny_dm_params, device)
        ds.SetPupil(A)
        batch = ds[0]
        with torch.no_grad():
            torch.testing.assert_close(
                wfs(batch["opd"], batch["pupil"]),
                wfs(batch["opd"]),
                rtol=0.0,
                atol=1e-6,
            )


def test_mask_edge_opd_extrapolation_eliminates_rim_tilt_cliff_and_gradcheck_float64(
    device,
):
    """8-connected 1-px linear OPD extrapolation onto amp == 0 pixels eliminates
    rim tilt centroid cliffs under subaperture upsampling (atol = 0.015 px) and
    passes float64 gradcheck on partially occluded binary half-annular masks."""
    params = {
        "Nres": 64,
        "D": 8.0,
        "Wavelength": 700e-9,
        "nSubap": 8,
        "nPixPerSubap": 8,
        "sampling": 1.0,
        "spotCrosstalk": True,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs = ShackHartmannWFS(params, device).eval()
    binary_pupil = wfs.pupil.to(dtype=torch.float32)

    coords = (torch.arange(64, device=device, dtype=torch.float32) - 31.5) / 64.0 * 8.0
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    # Test pure x-tilt, pure y-tilt, and oblique diagonal tilt in one batch
    alpha = 1.2 * 700e-9
    opd_unmasked = torch.stack(
        [alpha * xx, -0.9 * alpha * yy, 0.8 * alpha * xx + 0.6 * alpha * yy], dim=0
    )
    opd_masked = opd_unmasked * binary_pupil.unsqueeze(0)

    with torch.no_grad():
        slopes_masked = wfs.GetSlopes(opd_masked, subtract_reference=True)
        slopes_unmasked = wfs.GetSlopes(opd_unmasked, subtract_reference=True)

    valid = wfs.valid_subaps
    torch.testing.assert_close(
        slopes_masked[:, :, valid],
        slopes_unmasked[:, :, valid],
        rtol=0.0,
        atol=0.015,
    )

    # Exercise thin-filament nearest-neighbor fallback (1-px wide support: no 2-step interior pair)
    thin_amp = torch.zeros(1, 1, 6, 6, device=device)
    thin_amp[:, :, 3, 3] = 1.0
    thin_opd = torch.zeros(1, 1, 6, 6, device=device)
    thin_opd[:, :, 3, 3] = 2.5e-7
    extrap_thin = wfs._extrapolate_opd_mask_edges(thin_opd, thin_amp)
    assert torch.allclose(extrap_thin[0, 0, 2:5, 2:5], torch.full((3, 3), 2.5e-7, device=device))
    assert float(extrap_thin[0, 0, 0, 0].item()) == 0.0

    # Double-precision gradcheck on binary half-annular pupil with amp == 0 exterior pixels
    gc_device = torch.device("cpu") if device.type == "mps" else device
    wfs_f64 = ShackHartmannWFS(
        {
            "Nres": 8,
            "D": 8.0,
            "Wavelength": 700e-9,
            "nSubap": 2,
            "nPixPerSubap": 6,
            "sampling": 0.8,
            "spotCrosstalk": True,
            "centralObstruction": 0.35,
            "useNoise": False,
        },
        gc_device,
    ).double().eval()
    half_annular = wfs_f64.pupil.to(dtype=torch.float64).clone()
    half_annular[:, :3] = 0.0
    assert (half_annular == 0.0).any() and (half_annular > 0.0).any()
    wfs_f64.SetPupil(half_annular)

    torch.manual_seed(7)
    opd_units = (
        0.5 * torch.randn(1, 8, 8, device=gc_device, dtype=torch.float64)
    ).requires_grad_()

    assert torch.autograd.gradcheck(
        lambda x: wfs_f64(x * 1e-7),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    assert torch.autograd.gradcheck(
        lambda x: wfs_f64.GetSlopes(x * 1e-7),
        (opd_units,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_shack_hartmann_detector_binning_slopes_validation_and_calibrator(
    tiny_dm_params, device
):
    """detectorBinning sums b x b blocks linearly into (B, Ndet, Ndet), supports
    odd/non-multiple Nres, extracts binned centroids when nPixPerSubap % b == 0,
    raises ValueError when nPixPerSubap % b != 0 or Npix % b != 0, and works
    end-to-end with TwinCalibrator."""
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.TwinCalibrator import TwinCalibrator

    base = {
        "Nres": 16,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": 4,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    opd = 45e-9 * torch.randn(2, 16, 16, device=device)

    # 1. Divisible nPixPerSubap = 8, detectorBinning = 2 -> Npix = 32, Ndet = 16
    wfs8_b1 = ShackHartmannWFS(dict(base, nPixPerSubap=8, detectorBinning=1), device).eval()
    wfs8_b2 = ShackHartmannWFS(dict(base, nPixPerSubap=8, detectorBinning=2), device).eval()
    assert wfs8_b2.Npix == 32 and wfs8_b2.Ndet == 16
    assert wfs8_b2.extract_crop_base == 16
    np.testing.assert_allclose(wfs8_b2.pupil_centers, np.array([[8.0, 8.0]]))

    with torch.no_grad():
        f8_b1 = wfs8_b1(opd)
        f8_b2 = wfs8_b2(opd)
    assert f8_b2.shape == (2, 16, 16)
    torch.testing.assert_close(
        f8_b2, f8_b1.reshape(2, 16, 2, 16, 2).sum(dim=(2, 4)), rtol=0.0, atol=1e-6
    )

    slopes8_b2 = wfs8_b2.ExtractSlopes(f8_b2)
    assert slopes8_b2.shape == (2, 2, 4, 4)

    # Pure linear x-tilt of 1.0 lambda / d_sub -> +2.0 unbinned px, +1.0 binned px
    opd_tilt = _linear_x_tilt_opd(1, 16, 1.0, 500e-9 / 0.25, device)
    with torch.no_grad():
        s_unbinned = wfs8_b1.GetSlopes(opd_tilt)
        s_binned = wfs8_b2.GetSlopes(opd_tilt)
    sub_illum = wfs8_b1.pupil.float().view(4, 4, 4, 4).permute(0, 2, 1, 3).mean(dim=(-2, -1))
    interior = (sub_illum == 1.0) & wfs8_b1.valid_subaps
    torch.testing.assert_close(
        s_binned[:, 0, interior], 0.5 * s_unbinned[:, 0, interior], rtol=0.05, atol=0.05
    )

    # 2. Odd nPixPerSubap = 7, detectorBinning = 2 -> Npix = 28, Ndet = 14
    wfs7_b1 = ShackHartmannWFS(dict(base, nPixPerSubap=7, detectorBinning=1), device).eval()
    wfs7_b2 = ShackHartmannWFS(dict(base, nPixPerSubap=7, detectorBinning=2), device).eval()
    assert wfs7_b2.Npix == 28 and wfs7_b2.Ndet == 14
    with torch.no_grad():
        f7_b1 = wfs7_b1(opd)
        f7_b2 = wfs7_b2(opd)
    assert f7_b2.shape == (2, 14, 14)
    torch.testing.assert_close(
        f7_b2, f7_b1.reshape(2, 14, 2, 14, 2).sum(dim=(2, 4)), rtol=0.0, atol=1e-6
    )
    with pytest.raises(ValueError, match="nPixPerSubap"):
        wfs7_b2.ExtractSlopes(f7_b2)

    # 3. Non-divisible odd Nres = 25 with divisible Npix = 24 and detectorBinning = 2 -> Ndet = 12
    wfs_odd = ShackHartmannWFS(
        dict(base, Nres=25, nPixPerSubap=6, detectorBinning=2), device
    ).eval()
    assert wfs_odd.Npix == 24 and wfs_odd.Ndet == 12
    opd25 = (40e-9 * torch.randn(2, 25, 25, device=device)).requires_grad_()
    f_odd = wfs_odd(opd25)
    assert f_odd.shape == (2, 12, 12)
    f_odd.pow(2).sum().backward()
    assert opd25.grad is not None and torch.isfinite(opd25.grad).all() and opd25.grad.abs().sum() > 0

    with pytest.raises(ValueError, match="detectorBinning"):
        ShackHartmannWFS(dict(base, Nres=25, nPixPerSubap=6, detectorBinning=5), device)

    # 4. TwinCalibrator on binned (Ndet, Ndet) reference and (Nmodes, Ndet, Ndet) iMat
    cal_params = dict(base, nPixPerSubap=8, detectorBinning=2)
    bench_wfs = ShackHartmannWFS(
        cal_params, device, misreg={"rotationAngle": 2.0, "shiftX": 0.3, "shiftY": -0.2}
    ).eval()
    bench_dm = DeformableMirror(
        cal_params,
        tiny_dm_params,
        device,
        misreg={
            "rotationAngle": 90.0,
            "shiftX": 0.0,
            "shiftY": 0.0,
            "anamorphosisAngle": 0.0,
            "radialScaling": 0.0,
            "tangentialScaling": 0.0,
        },
    ).eval()
    M2C = bench_dm.MakeZernikeM2C(nModes=6)
    with torch.no_grad():
        bench_wfs.BuildReferenceIntensity()
        bench_wfs.BuildInteractionMatrix(bench_dm(M2C.T))
    bench_ref = bench_wfs.reference_intensity.clone()
    bench_imat = bench_wfs.iMat.clone()
    assert bench_ref.shape == (16, 16) and bench_imat.shape == (6, 16, 16)

    twin_wfs = ShackHartmannWFS(cal_params, device)
    twin_dm = DeformableMirror(cal_params, tiny_dm_params, device)
    cal = TwinCalibrator(twin_wfs, twin_dm, device)
    loss0 = cal.fit_pupil_to_reference(
        bench_ref, twin_wfs.parameters(), lr=2e-2, n_iter=1, live_plot=False
    )
    loss1 = cal.fit_pupil_to_reference(
        bench_ref, twin_wfs.parameters(), lr=2e-2, n_iter=15, live_plot=False
    )
    assert loss1 < loss0
    cal.rough_calibrate_dm(bench_imat, M2C)
    mode_idx = torch.arange(6, device=device)
    l_dm0, _, _ = cal.fit_dm_and_offsets(
        bench_imat, M2C, mode_idx, n_iter=1, fit_static_offsets=False, live_plot=False
    )
    l_dm1, _, _ = cal.fit_dm_and_offsets(
        bench_imat, M2C, mode_idx, n_iter=10, fit_static_offsets=False, live_plot=False
    )
    assert l_dm1 <= l_dm0
    cal.rebuild_reconstruction_matrix(M2C)
    cov = cal.crosstalk_diagnostic(bench_imat)
    assert cov.shape == (6, 6) and torch.isfinite(cov).all()


def test_shack_hartmann_companions_calibration_and_gradcheck_float64(device):
    """AddCompanions propagates off-axis sources through ShackHartmannWFS with
    companions=False/True calibration support, chromatic contrasts, and
    float64 gradcheck across (opd, separation, angle, contrast)."""
    from AI4AO.TorchPropagator import Companion

    params = {
        "Nres": 16,
        "D": 1.0,
        "Wavelength": 500e-9,
        "nSubap": 4,
        "nPixPerSubap": 8,
        "sampling": 2.0,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    wfs_star = ShackHartmannWFS(params, device).eval()
    _, modes = Zernike(wfs_star.pupil, j=4)
    modes = modes * 1e-8
    with torch.no_grad():
        wfs_star.BuildReferenceIntensity()
        wfs_star.BuildInteractionMatrix(modes)

    wfs_comp = ShackHartmannWFS(params, device).eval()
    sep = torch.tensor(0.25, device=device, requires_grad=True)
    ang = torch.tensor(35.0, device=device, requires_grad=True)
    con = torch.tensor(0.35, device=device, requires_grad=True)
    wfs_comp.AddCompanions([Companion(sep, ang, con)])

    with torch.no_grad():
        wfs_comp.BuildReferenceIntensity(companions=False)
        wfs_comp.BuildInteractionMatrix(modes, companions=False)
    torch.testing.assert_close(wfs_comp.reference_intensity, wfs_star.reference_intensity, rtol=0.0, atol=1e-7)
    torch.testing.assert_close(wfs_comp.iMat, wfs_star.iMat, rtol=0.0, atol=1e-7)

    with torch.no_grad():
        wfs_comp.BuildReferenceIntensity(companions=True)
        wfs_comp.BuildInteractionMatrix(modes, companions=True)
    assert not torch.allclose(wfs_comp.reference_intensity, wfs_star.reference_intensity, atol=1e-4)
    assert not torch.allclose(wfs_comp.iMat, wfs_star.iMat, atol=1e-4)

    opd = (40e-9 * torch.randn(2, 16, 16, device=device)).requires_grad_()
    weights = torch.linspace(0.2, 1.8, 32 * 32, device=device).reshape(32, 32)
    (wfs_comp(opd) * weights).sum().backward()
    for name, g in (("opd", opd.grad), ("sep", sep.grad), ("ang", ang.grad), ("con", con.grad)):
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name

    # Polychromatic chromatic companion contrast + wavelengthWeights parity against source-by-source sum
    poly_params = dict(
        params,
        Wavelength=[500e-9, 700e-9],
        wavelengthWeights=[0.4, 0.6],
        nPixPerSubap=12,
        Npix=64,
        sampling=0.75,
        spotCrosstalk=True,
    )
    wfs_poly = ShackHartmannWFS(poly_params, device).eval()
    chrom_con = torch.tensor([0.2, 0.5], device=device)
    wfs_poly.AddCompanions([Companion(0.25, -40.0, chrom_con)])
    opd_p = 35e-9 * torch.randn(2, 16, 16, device=device)
    with torch.no_grad():
        combined_per_wvl = wfs_poly.Propagator(opd_p, collapse_wvl=False)
        combined_collapsed = wfs_poly(opd_p)
        tilts, _ = wfs_poly._SceneTilts()
        wfs_poly.ClearCompanions()
        # Evaluate star and companion on the exact same polychromatic MFT grid (same n_eff)
        # over a wide unvignetted Npix=64 detector where per-source throughput is identical.
        i_star = wfs_poly.Propagator(opd_p, collapse_wvl=False)
        i_comp = wfs_poly.Propagator(opd_p + tilts[1], collapse_wvl=False)
        exp_w0 = (i_star[:, 0] + 0.2 * i_comp[:, 0]) / 1.2
        exp_w1 = (i_star[:, 1] + 0.5 * i_comp[:, 1]) / 1.5
        exp_collapsed = (0.4 * 1.2 * exp_w0 + 0.6 * 1.5 * exp_w1) / (0.4 * 1.2 + 0.6 * 1.5)
    torch.testing.assert_close(combined_per_wvl[:, 0], exp_w0, rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(combined_per_wvl[:, 1], exp_w1, rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(combined_collapsed, exp_collapsed, rtol=1e-4, atol=5e-5)
    assert torch.allclose(combined_collapsed.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)

    # Double-precision gradcheck w.r.t. (opd, separation, angle, contrast)
    gc_device = torch.device("cpu") if device.type == "mps" else device
    wfs64 = ShackHartmannWFS(
        {
            "Nres": 8,
            "D": 1.0,
            "Wavelength": [550e-9, 750e-9],
            "nSubap": 2,
            "nPixPerSubap": 4,
            "sampling": 1.5,
            "centralObstruction": 0.0,
            "useNoise": False,
        },
        gc_device,
    ).double().eval()
    opd_u = (0.4 * torch.randn(1, 8, 8, device=gc_device, dtype=torch.float64)).requires_grad_()
    sep64 = torch.tensor(0.2, device=gc_device, dtype=torch.float64, requires_grad=True)
    ang64 = torch.tensor(30.0, device=gc_device, dtype=torch.float64, requires_grad=True)
    con64 = torch.tensor([0.15, 0.35], device=gc_device, dtype=torch.float64, requires_grad=True)

    def _fn_frame(x, s, a, c):
        wfs64.companions = [Companion(s, a, c)]
        return wfs64(x * 1e-7)

    def _fn_slopes(x, s, a, c):
        wfs64.companions = [Companion(s, a, c)]
        return wfs64.GetSlopes(x * 1e-7)

    assert torch.autograd.gradcheck(
        _fn_frame, (opd_u, sep64, ang64, con64), eps=1e-6, atol=1e-4, rtol=1e-3
    )
    assert torch.autograd.gradcheck(
        _fn_slopes, (opd_u, sep64, ang64, con64), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_shack_hartmann_calibration_config_and_load_state_dict_roundtrip(
    device, tmp_path
):
    """CalibrationConfig / ApplyCalibrationConfig, WFS-backed SaveCalibration /
    LoadCalibration (including legacy top-level checkpoint keys), and plain
    load_state_dict post-hook all preserve ShackHartmannWFS operating points
    and smooth float32/float64 MakeSpiderPupil buffers."""
    from AI4AO.Utils import MakeSpiderPupil

    params = {
        "Nres": 16,
        "D": 8.0,
        "Wavelength": [550e-9, 750e-9],
        "wavelengthWeights": [0.3, 0.7],
        "nSubap": 4,
        "nPixPerSubap": 6,
        "pixelScale": 0.25,
        "spotCrosstalk": True,
        "FlipLeftRight": True,
        "FlipTopBottom": False,
        "centralObstruction": 0.0,
        "useNoise": False,
    }
    src = ShackHartmannWFS(
        params,
        device,
        misreg={"rotationAngle": 7.5, "shiftX": 1.2, "shiftY": -0.8, "radialScaling": 1.5},
        per_subap_calibration=True,
    )
    spider_pupil = MakeSpiderPupil(
        16,
        device=device,
        D=8.0,
        D_sec=2.8,
        spider_angles=(0.0, 90.0, 180.0, 270.0),
        spider_widths=0.45,
    )
    assert spider_pupil.dtype == torch.float32
    src.SetPupil(spider_pupil)
    src.subapAberrations = 35e-9 * torch.randn(16, 3, device=device)
    src.eval()

    ckpt_path = tmp_path / "sh_cal_cfg.pth"
    src.SaveCalibration(str(ckpt_path))
    raw_ckpt = torch.load(str(ckpt_path), map_location="cpu")
    assert set(raw_ckpt.keys()) == {"model", "config"}
    assert "misreg" in raw_ckpt["config"]

    dst = ShackHartmannWFS(
        {
            "Nres": 16,
            "D": 8.0,
            "Wavelength": 600e-9,
            "nSubap": 4,
            "nPixPerSubap": 6,
            "sampling": 2.0,
            "spotCrosstalk": False,
            "centralObstruction": 0.0,
            "useNoise": False,
        },
        device,
        per_subap_calibration=False,
    ).eval()
    assert dst.pupil.dtype == torch.bool
    dst.LoadCalibration(str(ckpt_path))

    assert dst.pupil.dtype == torch.float32
    torch.testing.assert_close(dst.pupil, src.pupil, rtol=0.0, atol=0.0)
    assert torch.equal(dst.pupil_logical[0], src.pupil_logical[0])
    assert torch.equal(dst.valid_subaps, src.valid_subaps)
    assert dst.flip_lr is True and dst.flip_tb is False
    assert dst.per_subap_calibration is True
    assert dst.spotCrosstalk is True
    assert dst.pixelScale == pytest.approx(0.25, rel=1e-6)
    opd = 45e-9 * torch.randn(2, 16, 16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(dst(opd), src(opd), rtol=0.0, atol=1e-6)
        torch.testing.assert_close(dst.reference_intensity, src.reference_intensity, rtol=0.0, atol=1e-6)

    # Plain load_state_dict post-hook preserves smooth float32 pupil, pupil_logical,
    # pupil_centers, reference_intensity, and forward output
    plain = ShackHartmannWFS(params, device, per_subap_calibration=True).eval()
    assert plain.pupil.dtype == torch.bool
    plain.load_state_dict(src.state_dict())
    assert plain.pupil.dtype == torch.float32
    torch.testing.assert_close(plain.pupil, src.pupil, rtol=0.0, atol=0.0)
    assert torch.equal(plain.pupil_logical[0], src.pupil_logical[0])
    np.testing.assert_array_equal(plain.pupil_centers, src.pupil_centers)
    torch.testing.assert_close(plain.reference_intensity, src.reference_intensity, rtol=0.0, atol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(plain(opd), src(opd), rtol=0.0, atol=1e-6)

    # Legacy top-level checkpoint keys (pre-CalibrationConfig format) load cleanly
    legacy_path = tmp_path / "sh_legacy_cal.pth"
    legacy_misreg, _ = src.GetMisreg()
    torch.save(
        {
            "model": src.state_dict(),
            "misreg": legacy_misreg,
            "per_subap_calibration": True,
        },
        str(legacy_path),
    )
    legacy_dst = ShackHartmannWFS(params, device, per_subap_calibration=False).eval()
    legacy_dst.LoadCalibration(str(legacy_path))
    assert legacy_dst.per_subap_calibration is True
    assert legacy_dst.pupil.dtype == torch.float32
    torch.testing.assert_close(legacy_dst.pupil, src.pupil, rtol=0.0, atol=0.0)
    with torch.no_grad():
        torch.testing.assert_close(legacy_dst(opd), src(opd), rtol=0.0, atol=1e-6)
