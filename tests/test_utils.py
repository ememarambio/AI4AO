"""Tests for AI4AO.Utils. Generic PyTorch/matplotlib helpers with no AO-domain
dependency -- runs entirely on CPU with the Agg backend set in conftest.py."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from AI4AO.Utils import (
    imshow,
    imshow_multiple,
    MakePupil,
    DelayLine,
    seed_everything,
    CenterPSF,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_imshow_shapes_wh_cwh_bcwh():
    fig, axes = imshow(torch.randn(8, 8))
    assert len(axes) == 1

    fig, axes = imshow(torch.randn(3, 8, 8))
    assert len(axes) == 3

    fig, axes = imshow(torch.randn(2, 3, 8, 8))
    assert len(axes) == 6


def test_imshow_rejects_bad_ndim():
    with pytest.raises(ValueError):
        imshow(torch.randn(2, 2, 2, 2, 2))


def test_imshow_update_mode_axis_count_mismatch():
    fig, axes = imshow(torch.randn(2, 3, 8, 8))
    with pytest.raises(ValueError):
        imshow(torch.randn(1, 1, 8, 8), fig=fig, axes=axes)


def test_imshow_scale_reference_uses_reference_clim_not_tensor_clim():
    tensor = torch.zeros(8, 8)
    reference = torch.zeros(8, 8)
    reference[0, 0] = -3.0
    reference[0, 1] = 7.0

    fig, axes = imshow(tensor, scale_reference=reference)

    assert axes[0].images[0].get_clim() == (-3.0, 7.0)


def test_imshow_scale_reference_respects_max_channel_number():
    tensor = torch.zeros(3, 8, 8)
    reference = torch.zeros(3, 8, 8)
    reference[0] = 1.0
    reference[1] = 5.0  # excluded by max_channel_number=1, below
    reference[2] = 9.0

    fig, axes = imshow(tensor, scale_reference=reference, max_channel_number=1)

    assert len(axes) == 1
    assert axes[0].images[0].get_clim() == (1.0, 1.0)


def test_imshow_scale_reference_update_mode_applies_shared_clim():
    tensor = torch.zeros(2, 8, 8)
    ref1 = torch.zeros(2, 8, 8)
    ref1[0] = -1.0
    ref1[1] = 1.0

    fig, axes = imshow(tensor, scale_reference=ref1)
    assert axes[0].images[0].get_clim() == (-1.0, 1.0)
    assert axes[1].images[0].get_clim() == (-1.0, 1.0)

    ref2 = torch.zeros(2, 8, 8)
    ref2[0] = -10.0
    ref2[1] = 10.0
    imshow(tensor, fig=fig, axes=axes, scale_reference=ref2)

    assert axes[0].images[0].get_clim() == (-10.0, 10.0)
    assert axes[1].images[0].get_clim() == (-10.0, 10.0)


def test_imshow_multiple_shapes():
    tensors = [torch.randn(8, 8), torch.randn(2, 8, 8)]
    fig, axes = imshow_multiple(tensors)
    assert len(axes) == 2
    assert len(axes[0]) == 1
    assert len(axes[1]) == 2


def test_imshow_multiple_per_item_dict_overrides_shared_kwargs():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "cmap": "gray", "vmin": 0.0, "vmax": 1.0},
    ]
    fig, axes = imshow_multiple(tensors, cmap="viridis")

    shared_image = axes[0][0].images[0]
    override_image = axes[1][0].images[0]

    assert shared_image.get_cmap().name == "viridis"
    assert override_image.get_cmap().name == "gray"
    assert override_image.get_clim() == (0.0, 1.0)


def test_imshow_multiple_dict_title_overrides_shared_title():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "title": "dict title"},
    ]
    fig, axes = imshow_multiple(tensors, title="shared title")

    assert fig.axes[0].get_title() == "shared title"
    assert fig.axes[1].get_title() == "dict title"


def test_imshow_multiple_scale_reference_via_dict_item():
    phase = torch.zeros(8, 8)
    phase[0, 0] = -4.0
    phase[0, 1] = 4.0

    residual = torch.zeros(8, 8)  # own min/max would be (0, 0)

    tensors = [
        {"tensor": phase, "same_scale": True},
        {"tensor": residual, "scale_reference": phase},
    ]
    fig, axes = imshow_multiple(tensors)

    assert axes[0][0].images[0].get_clim() == (-4.0, 4.0)
    assert axes[1][0].images[0].get_clim() == (-4.0, 4.0)


def test_imshow_multiple_dict_missing_tensor_key_raises():
    with pytest.raises(ValueError):
        imshow_multiple([{"cmap": "gray"}])


def test_imshow_multiple_subplot_grid_layout():
    tensors = [torch.randn(8, 8) for _ in range(3)]
    fig, axes = imshow_multiple(tensors, subplot_grid=(2, 2))

    assert len(axes) == 3
    geometries = {ax.get_subplotspec().get_geometry()[:2] for ax in fig.axes}
    assert geometries == {(2, 2)}


def test_imshow_multiple_subplot_grid_too_small_raises():
    tensors = [torch.randn(8, 8) for _ in range(3)]
    with pytest.raises(ValueError):
        imshow_multiple(tensors, subplot_grid=(1, 2))


def test_imshow_multiple_update_mode_applies_per_item_overrides():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "vmin": -2.0, "vmax": 2.0},
    ]
    fig, axes = imshow_multiple(tensors)

    updated_tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "vmin": -3.0, "vmax": 3.0},
    ]
    imshow_multiple(updated_tensors, fig=fig, axes=axes)

    assert axes[1][0].images[0].get_clim() == (-3.0, 3.0)


def test_make_pupil_default_shape_dtype_and_circularity(device):
    nPx = 16
    pupil = MakePupil(nPx, device)

    assert pupil.shape == (nPx, nPx)
    assert pupil.dtype == torch.bool
    assert 0 < pupil.sum() < nPx * nPx


def test_make_pupil_central_obstruction_excludes_center(device):
    nPx = 16
    full = MakePupil(nPx, device)
    annular = MakePupil(nPx, device, central_obstruction=0.3)

    assert annular.sum() < full.sum()
    center = nPx // 2
    assert not annular[center, center]
    assert full[center, center]


def test_make_pupil_shift_moves_centroid(device):
    nPx = 32
    pupil0 = MakePupil(nPx, device)
    pupil1 = MakePupil(nPx, device, shift_x=1.0)

    assert pupil0[:,:2].sum() > pupil1[:,:2].sum()


def test_make_pupil_upscale_soft_edge_matches_hard_edge_transmission(device):
    nPx = 24
    hard = MakePupil(nPx, device)
    soft = MakePupil(nPx, device, upscale=8)

    assert soft.dtype != torch.bool
    assert soft.min() >= 0 and soft.max() <= 1
    # Boundary anti-aliasing redistributes mass across the pupil's ~2*pi*Rpx edge
    # pixels, so hard- vs. soft-edge totals only need to be in the same ballpark.
    assert torch.allclose(soft.sum(), hard.sum().float(), atol=3 * nPx)


# ---------------------------------------------------------------------------
# seed_everything / DelayLine
# ---------------------------------------------------------------------------

def test_seed_everything_seeds_torch_and_numpy():
    seed_everything(7)
    a = (torch.rand(3), np.random.rand(3))
    seed_everything(7)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def _pushes(line, n):
    """Push outputs 1, 2, ..., n (as 1-element tensors); return what read() gives after each."""
    out = []
    for v in range(1, n + 1):
        line.push(torch.tensor([float(v)]))
        out.append(float(line.read()))
    return out


def test_delay_line_zero_returns_newest():
    assert _pushes(DelayLine(0), 4) == [1.0, 2.0, 3.0, 4.0]


def test_delay_line_integer_delay_reads_zeros_until_filled():
    assert _pushes(DelayLine(2), 5) == [0.0, 0.0, 1.0, 2.0, 3.0]


def test_delay_line_fractional_delay_interpolates():
    d1, d2 = _pushes(DelayLine(1), 6), _pushes(DelayLine(2), 6)
    assert _pushes(DelayLine(1.5), 6) == pytest.approx([(a + b) / 2 for a, b in zip(d1, d2)])
    d0 = _pushes(DelayLine(0), 6)
    assert _pushes(DelayLine(0.25), 6) == pytest.approx([0.75 * a + 0.25 * b for a, b in zip(d0, d1)])


def test_delay_line_negative_delay_raises():
    with pytest.raises(ValueError):
        DelayLine(-0.5)


def test_delay_line_read_before_push_raises():
    with pytest.raises(RuntimeError):
        DelayLine(1).read()


# ---------------------------------------------------------------------------
# estimate_psf_sampling
# ---------------------------------------------------------------------------

def _noisy_psf(sampling, device, Nres=48, crop=None, photons=1e7, background=5.0):
    from AI4AO.TorchPropagator import WFS
    wfs = WFS({"Nres": Nres, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.3,
               "useNoise": False, "Wavelength": 700e-9}, device)
    opd = 20e-9 * torch.randn(1, Nres, Nres, device=device)    # close to diffraction limited
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    psf = FocalPlaneWFS.from_wfs(wfs, sampling=sampling, fov_pix=crop)(opd)[0]
    psf = psf / psf.sum()
    return torch.poisson(psf * photons + background)


@pytest.mark.parametrize("k", [26, 34, 48])         # samplings (48 + 2k) / 48: 2.08, 2.42, 3.0
@pytest.mark.parametrize("crop_fraction", [None, 0.6])
def test_estimate_psf_sampling_recovers_sampling(device, k, crop_fraction):
    from AI4AO.Utils import estimate_psf_sampling
    sampling = (48 + 2 * k) / 48                    # exactly what the camera's FFT produces
    crop = None if crop_fraction is None else int(crop_fraction * sampling * 48)
    estimate = estimate_psf_sampling(_noisy_psf(sampling, device, crop=crop))
    assert isinstance(estimate, float)
    assert estimate == pytest.approx(sampling, rel=0.01)


def test_estimate_psf_sampling_raises_below_nyquist(device):
    from AI4AO.Utils import estimate_psf_sampling
    with pytest.raises(ValueError, match="Nyquist"):
        estimate_psf_sampling(_noisy_psf(1.5, device))


# ---------------------------------------------------------------------------
# jacobian_column
# ---------------------------------------------------------------------------

def test_jacobian_column_matches_full_jacobian():
    from AI4AO.Utils import jacobian_column
    w = torch.randn(3, requires_grad=True)
    A = torch.randn(4, 3)

    def f(v):
        return torch.sin(A @ v) * v.sum()

    J = torch.autograd.functional.jacobian(f, w.detach())
    y = f(w)
    for k in range(3):
        assert torch.allclose(jacobian_column(y, w, k), J[:, k], atol=1e-6)


def test_jacobian_column_through_wfs_matches_finite_difference(tiny_wfs_params, device):
    """d(frame)/d(maskShifts[0, 0]) through the Pyramid propagation, vs a central FD."""
    from AI4AO import PyramidWFS
    from AI4AO.Utils import jacobian_column
    wfs = PyramidWFS(tiny_wfs_params(), device)
    # Off the nominal maskShifts = 1: there the facet boundaries x = +-y pass through
    # pixel centres, where the max over facets has a kink (one-sided slopes differ), so
    # a central difference and autograd's subgradient legitimately disagree.
    with torch.no_grad():
        wfs.maskShifts += 0.02 * torch.randn_like(wfs.maskShifts)
    wfs.train()
    opd = 30e-9 * torch.randn(1, 12, 12, device=device)

    def frame():
        wfs.BuildMask()
        return wfs(opd)

    J = jacobian_column(frame(), wfs.maskShifts, 0)
    h = 1e-3
    with torch.no_grad():
        wfs.maskShifts[0, 0] += h; fp = frame()
        wfs.maskShifts[0, 0] -= 2 * h; fm = frame()
        wfs.maskShifts[0, 0] += h
    fd = (fp - fm) / (2 * h)
    assert J.shape == fd.shape
    assert (J - fd).norm() / fd.norm() < 1e-2


# ---------------------------------------------------------------------------
# figure_to_rgb / save_gif
# ---------------------------------------------------------------------------

def _gif_frames(n=5, cmap="RdBu_r"):
    from AI4AO.Utils import figure_to_rgb
    fig, ax = plt.subplots(figsize=(2, 1.5), dpi=40)
    im = ax.imshow(np.zeros((6, 6)), cmap=cmap, vmin=-1, vmax=1)
    frames = []
    for k in range(n):
        im.set_data(np.sin(np.arange(36).reshape(6, 6) / 3 + k))
        frames.append(figure_to_rgb(fig))
    plt.close(fig)
    return frames


def test_figure_to_rgb_shape_and_dtype():
    frames = _gif_frames(1)
    assert frames[0].shape == (60, 80, 3) and frames[0].dtype == np.uint8


@pytest.mark.parametrize("cmaps", [None, ["RdBu_r"]])
def test_save_gif_writes_frames_white_background_and_durations(tmp_path, cmaps):
    from PIL import Image
    from AI4AO.Utils import save_gif
    frames = _gif_frames(5)
    path = tmp_path / "anim.gif"
    mb = save_gif(frames, path, fps=10, colors=64, cmaps=cmaps, hold_first=0.5, hold_last=1.0)
    assert mb == pytest.approx(path.stat().st_size / 1e6)
    im = Image.open(path)
    assert im.n_frames == 5 and im.size == (80, 60)
    durations = []
    for k in range(im.n_frames):
        im.seek(k)
        durations.append(im.info["duration"])
        assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)   # figure background
    assert durations == [600, 100, 100, 100, 1100]


def test_save_gif_colormap_palette_keeps_colormap_extremes(tmp_path):
    """The fixed palette holds the colormap's end colours exactly."""
    import matplotlib
    from PIL import Image
    from AI4AO.Utils import save_gif
    frames = _gif_frames(3)
    path = tmp_path / "anim.gif"
    save_gif(frames, path, colors=64, cmaps=["RdBu_r"])
    palette = np.array(Image.open(path).convert("P").getpalette()[: 3 * 64]).reshape(-1, 3)
    for t in (0.0, 1.0):
        rgb = np.round(np.array(matplotlib.colormaps["RdBu_r"](t)[:3]) * 255)
        assert (np.abs(palette - rgb).sum(axis=1) == 0).any()


def test_save_gif_too_many_colormaps_raises(tmp_path):
    from AI4AO.Utils import save_gif
    with pytest.raises(ValueError):
        save_gif(_gif_frames(2), tmp_path / "a.gif", colors=20, cmaps=["RdBu_r", "viridis", "magma", "gray"])


# ---------------------------------------------------------------------------
# MakeSpiderPupil: analytical geometry, validation, and float64 gradcheck
# ---------------------------------------------------------------------------

def test_spider_pupil_subaru_ao188_ircs_geometry(device):
    import AI4AO
    from AI4AO.Utils import MakeSpiderPupil

    assert AI4AO.MakeSpiderPupil is MakeSpiderPupil

    n_res = 256
    d_tel = 7.92223
    d_sec = 2.59767
    dx = d_tel / n_res
    pupil = MakeSpiderPupil(
        n_res,
        device=device,
        D=d_tel,
        D_sec=d_sec,
        spider_angles=(51.75, -51.75, 128.25, 231.75),
        spider_widths=0.224,
        spider_offsets=((0.639, 0.0), (0.639, 0.0), (-0.639, 0.0), (-0.639, 0.0)),
        tau=0.35 * dx,
    )

    assert pupil.shape == (256, 256)
    assert pupil.dtype == torch.float32
    assert torch.isfinite(pupil).all()
    assert float(pupil.min().item()) >= 0.0
    assert float(pupil.max().item()) <= 1.0

    # Effective illuminated area matches Subaru AO188+IRCS (41.54 m^2, rtol=0.01)
    eff_area = float((pupil.sum() * (dx ** 2)).item())
    assert eff_area == pytest.approx(41.54, rel=0.01)

    # 32 x 32 Shack-Hartmann subapertures with mean transmission >= 0.5
    subap_illum = pupil.view(32, 8, 32, 8).mean(dim=(1, 3))
    n_valid = int((subap_illum >= 0.5).sum().item())
    assert 680 <= n_valid <= 692

    # Subaru asymmetric spider pair is symmetric across both x and y axes
    assert torch.allclose(pupil, pupil.flip(-1), atol=1e-4)
    assert torch.allclose(pupil, pupil.flip(-2), atol=1e-4)


def test_spider_pupil_circular_limit_central_obstruction_and_validation(device):
    from AI4AO.Utils import MakeSpiderPupil

    n_res = 64
    d_tel = 2.0
    dx = d_tel / n_res
    pupil = MakeSpiderPupil(n_res, device=device, D=d_tel)

    assert pupil.shape == (64, 64)
    coords = (torch.arange(n_res, device=device, dtype=torch.float32) - (n_res - 1) / 2.0) * dx
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(x.pow(2) + y.pow(2))

    assert torch.all(pupil[r < 0.9] > 0.999)
    assert torch.all(pupil[r > 1.1] < 0.001)
    assert torch.allclose(pupil, pupil.flip(-1), atol=1e-6)
    assert torch.allclose(pupil, pupil.flip(-2), atol=1e-6)

    # central_obstruction fraction matches explicit D_sec = central_obstruction * D
    p_co = MakeSpiderPupil(n_res, device=device, D=4.0, central_obstruction=0.3)
    p_ds = MakeSpiderPupil(n_res, device=device, D=4.0, D_sec=1.2)
    assert torch.allclose(p_co, p_ds, atol=1e-7)

    # Validation errors
    with pytest.raises(ValueError, match="nPx"):
        MakeSpiderPupil(0, device=device)
    with pytest.raises(ValueError, match="D must be"):
        MakeSpiderPupil(16, device=device, D=-1.0)
    with pytest.raises(ValueError, match="not both"):
        MakeSpiderPupil(16, device=device, D=2.0, D_sec=0.5, central_obstruction=0.25)
    with pytest.raises(ValueError, match="tau"):
        MakeSpiderPupil(16, device=device, D=2.0, tau=0.0)
    with pytest.raises(ValueError, match="spider_widths"):
        MakeSpiderPupil(16, device=device, D=2.0, spider_angles=(0.0,), spider_widths=-0.1)
    with pytest.raises(ValueError, match="grid_diameter"):
        MakeSpiderPupil(16, device=device, D=2.0, grid_diameter=-2.0)


@pytest.mark.parametrize("n_res", [16, 17])
def test_spider_pupil_gradcheck_float64_even_and_odd(n_res, device):
    from AI4AO.Utils import MakeSpiderPupil

    grid_d = 8.0
    tau = 0.5 * (grid_d / n_res)

    D = torch.tensor(7.6, device=device, dtype=torch.float64, requires_grad=True)
    D_sec = torch.tensor(2.4, device=device, dtype=torch.float64, requires_grad=True)
    shift_x = torch.tensor(0.23, device=device, dtype=torch.float64, requires_grad=True)
    shift_y = torch.tensor(-0.17, device=device, dtype=torch.float64, requires_grad=True)
    spider_angles = torch.tensor([37.0, 148.0], device=device, dtype=torch.float64, requires_grad=True)
    spider_widths = torch.tensor([0.35, 0.42], device=device, dtype=torch.float64, requires_grad=True)
    spider_offsets = torch.tensor(
        [[0.45, -0.15], [-0.35, 0.25]],
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )

    def _fn(d, ds, sx, sy, ang, wid, off):
        return MakeSpiderPupil(
            n_res,
            device=device,
            D=d,
            D_sec=ds,
            shift_x=sx,
            shift_y=sy,
            spider_angles=ang,
            spider_widths=wid,
            spider_offsets=off,
            tau=tau,
            grid_diameter=grid_d,
        )

    out = _fn(D, D_sec, shift_x, shift_y, spider_angles, spider_widths, spider_offsets)
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()

    assert torch.autograd.gradcheck(
        _fn,
        (D, D_sec, shift_x, shift_y, spider_angles, spider_widths, spider_offsets),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_spider_pupil_odd_grid_center_hub_coincidence_finite_gradients(device):
    from AI4AO.Utils import MakeSpiderPupil

    n_res = 17  # center pixel (8, 8) sits at exact (0.0, 0.0)
    grid_d = 8.0
    tau = 0.5 * (grid_d / n_res)

    dtype = torch.float32 if device.type == "mps" else torch.float64

    D = torch.tensor(7.6, device=device, dtype=dtype, requires_grad=True)
    D_sec = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)
    shift_x = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)
    shift_y = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)
    spider_angles = torch.tensor([35.0, 145.0], device=device, dtype=dtype, requires_grad=True)
    spider_widths = torch.tensor([0.35, 0.40], device=device, dtype=dtype, requires_grad=True)
    spider_offsets = torch.zeros((2, 2), device=device, dtype=dtype, requires_grad=True)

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
    # Use a non-symmetric spatial weight so shift_x/shift_y gradients are non-zero too.
    wx = torch.linspace(0.5, 2.5, n_res, device=device, dtype=dtype).view(1, -1)
    wy = torch.linspace(0.7, 1.9, n_res, device=device, dtype=dtype).view(-1, 1)
    (pupil * wx * wy).sum().backward()

    for name, param in [
        ("D", D),
        ("D_sec", D_sec),
        ("shift_x", shift_x),
        ("shift_y", shift_y),
        ("spider_angles", spider_angles),
        ("spider_widths", spider_widths),
        ("spider_offsets", spider_offsets),
    ]:
        assert param.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} got non-finite gradient"
        assert not torch.allclose(param.grad, torch.zeros_like(param.grad)), f"{name} got zero gradient"


def _gaussian(N, cy, cx, sigma=2.0):
    y, x = torch.meshgrid(torch.arange(N, dtype=torch.float64), torch.arange(N, dtype=torch.float64), indexing="ij")
    return torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


def test_center_psf_recenters_subpixel_shift():
    N, size = 64, 21
    psf = torch.stack([_gaussian(N, 20.3, 41.7), _gaussian(N, 35.6, 28.2)])
    out = CenterPSF(psf, size)
    assert out.shape == (2, size, size)
    x = torch.arange(size, dtype=torch.float64) - size // 2
    total = out.sum(dim=(-2, -1))
    torch.testing.assert_close((out.sum(-1) * x).sum(-1) / total, torch.zeros(2, dtype=torch.float64), atol=1e-3, rtol=0)
    torch.testing.assert_close((out.sum(-2) * x).sum(-1) / total, torch.zeros(2, dtype=torch.float64), atol=1e-3, rtol=0)
    # same shape as a centered Gaussian, up to the smoothing of bilinear interpolation
    expected = _gaussian(size, size // 2, size // 2)
    torch.testing.assert_close(out / out.amax(dim=(-2, -1), keepdim=True), expected.expand(2, -1, -1), atol=5e-2, rtol=0)


def test_center_psf_second_step_rejects_distant_source():
    # A faint source far from the core biases the full-frame centroid; the
    # second step (centroid of the crop) removes most of that bias.
    N, size = 64, 15
    psf = (_gaussian(N, 32.0, 32.0) + 0.05 * _gaussian(N, 32.0, 60.0))[None]
    x = torch.arange(size, dtype=torch.float64) - size // 2
    def dx(img):
        return float((img.sum(-2) * x).sum() / img.sum())
    assert abs(dx(CenterPSF(psf, size, steps=2)[0])) < 0.5 * abs(dx(CenterPSF(psf, size, steps=1)[0]))


# ---------------------------------------------------------------------------
# band_centre and a band-valued WFSParams["Wavelength"] (RepoReview 2026-12-01 PHY-13)
# ---------------------------------------------------------------------------

def test_band_centre_scalar_is_exact_and_band_is_min_max_mean(device):
    from AI4AO.Utils import band_centre
    assert band_centre(635e-9) == 635e-9
    assert band_centre(torch.tensor([800e-9, 600e-9, 650e-9])) == pytest.approx(700e-9, rel=1e-12)
    on_dev = band_centre(torch.tensor([600e-9, 800e-9], device=device))
    assert isinstance(on_dev, float)
    assert on_dev == pytest.approx(700e-9, rel=1e-6)
    with pytest.raises(ValueError):
        band_centre([])
    with pytest.raises(ValueError):
        band_centre([-1e-6])


def test_dm_and_datasets_accept_a_wavelength_band(tiny_wfs_params, tiny_atmos_params,
                                                   tiny_loop_params, tiny_dm_params, device):
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.InfinitePhaseScreen import InfinitePhaseScreen
    from AI4AO.PhaseDataset import PhaseDataset
    mono = tiny_wfs_params()
    mono["Wavelength"] = 700e-9
    band = dict(mono, Wavelength=[600e-9, 700e-9, 800e-9])

    dm_band = DeformableMirror(band, tiny_dm_params, device)
    dm_mono = DeformableMirror(mono, tiny_dm_params, device)
    assert dm_band.wavelength == pytest.approx(700e-9, rel=1e-12)
    assert torch.allclose(dm_band.MakeZernikeM2C(5), dm_mono.MakeZernikeM2C(5))

    for cls in (PhaseDataset, InfinitePhaseScreen):
        ds = cls(band, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
        assert ds.wavelength == pytest.approx(700e-9, rel=1e-12)
        assert torch.isfinite(ds[0]["opd"]).all()


def test_check_params_layout_names_the_new_place_of_each_key():
    from AI4AO.Utils import check_params_layout
    check_params_layout({"Nres": 40, "detectorBinning": 2}, "WFSParams")
    check_params_layout({"loopFrequency": 500}, "LoopParams")
    with pytest.raises(ValueError, match=r"'Substract_Reference' -> PreprocessParams\[\"subtractReference\"\]"):
        check_params_layout({"Substract_Reference": True}, "WFSParams")
    with pytest.raises(ValueError, match=r"'Extract_pupils' -> nowhere"):
        check_params_layout({"Extract_pupils": True}, "WFSParams")


def test_datasets_refuse_the_wind_in_loop_params(tiny_wfs_params, tiny_atmos_params, tiny_loop_params,
                                                 tiny_dm_params, device):
    from AI4AO.InfinitePhaseScreen import InfinitePhaseScreen
    from AI4AO.PhaseDataset import PhaseDataset
    loop = dict(tiny_loop_params, windSpeedVector=[1, 10])
    for cls in (PhaseDataset, InfinitePhaseScreen):
        with pytest.raises(ValueError, match=r"AtmosParams\[\"windSpeedVector\"\]"):
            cls(tiny_wfs_params(), tiny_atmos_params, loop, tiny_dm_params, device)


# ---------------------------------------------------------------------------
# default_device / fused_optimizer_supported
# ---------------------------------------------------------------------------

def test_default_device_precedence(monkeypatch):
    import AI4AO
    from AI4AO.Utils import default_device

    assert AI4AO.default_device is default_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device() == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device() == "mps"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert default_device() == "cpu"


def test_fused_optimizer_supported(device):
    from AI4AO.Utils import fused_optimizer_supported

    assert fused_optimizer_supported("cpu") is False
    assert fused_optimizer_supported(torch.device("cpu")) is False
    assert fused_optimizer_supported("cuda") is True
    assert fused_optimizer_supported("cuda:0") is True
    assert fused_optimizer_supported("mps") is True

    if device.type == "mps":
        p = torch.nn.Parameter(torch.ones(4, device=device))
        opt = torch.optim.AdamW([p], lr=1e-2, fused=True)
        loss = (p ** 2).sum()
        loss.backward()
        opt.step()
        assert torch.isfinite(p).all()


def test_mps_safe_pinv_and_lstsq_above_32kb_no_warning_and_autograd_parity(device):
    import warnings
    from AI4AO.Utils import MakePupil, mps_safe_lstsq, mps_safe_pinv

    # 64 x 64 grid -> 4096 pixels; (3, 4096) float32 = 49,152 bytes > 32,768 bytes.
    # Mask half the columns (annular / obstructed pupil) to verify finite gradients on masked inputs.
    pupil = MakePupil(64, "cpu", central_obstruction=0.35).flatten()  # (4096,) bool
    base_A = torch.randn(3, 4096, dtype=torch.float32) * pupil.float().unsqueeze(0)
    weight_out = torch.randn(4096, 3, dtype=torch.float32)

    A_cpu = base_A.clone().requires_grad_(True)
    pinv_cpu = mps_safe_pinv(A_cpu)
    (pinv_cpu * weight_out).sum().backward()
    assert A_cpu.grad is not None and torch.isfinite(A_cpu.grad).all()

    A_dev = base_A.to(device).detach().requires_grad_(True)
    w_dev = weight_out.to(device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pinv_dev = mps_safe_pinv(A_dev)
        (pinv_dev * w_dev).sum().backward()

    svd_warnings = [w for w in caught if "linalg.svd" in str(w.message)]
    assert not svd_warnings, f"Unexpected linalg.svd warning: {svd_warnings}"
    assert pinv_dev.device.type == device.type
    assert pinv_dev.dtype == torch.float32
    assert A_dev.grad is not None and torch.isfinite(A_dev.grad).all()
    torch.testing.assert_close(pinv_dev.cpu(), pinv_cpu.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(A_dev.grad.cpu(), A_cpu.grad, rtol=1e-4, atol=1e-6)

    # mps_safe_lstsq above 32 KB: (500, 24) float32 = 48,000 bytes > 32,768 bytes
    L_base = torch.randn(500, 24, dtype=torch.float32)
    rhs_base = torch.randn(500, 2, dtype=torch.float32)
    w_sol = torch.randn(24, 2, dtype=torch.float32)

    L_cpu = L_base.clone().requires_grad_(True)
    rhs_cpu = rhs_base.clone().requires_grad_(True)
    sol_cpu = mps_safe_lstsq(L_cpu, rhs_cpu)
    (sol_cpu * w_sol).sum().backward()

    L_dev = L_base.to(device).detach().requires_grad_(True)
    rhs_dev = rhs_base.to(device).detach().requires_grad_(True)
    with warnings.catch_warnings(record=True) as caught_ls:
        warnings.simplefilter("always")
        sol_dev = mps_safe_lstsq(L_dev, rhs_dev)
        (sol_dev * w_sol.to(device)).sum().backward()

    svd_warnings_ls = [w for w in caught_ls if "linalg.svd" in str(w.message)]
    assert not svd_warnings_ls, f"Unexpected linalg.svd warning: {svd_warnings_ls}"
    assert sol_dev.device.type == device.type
    assert L_dev.grad is not None and torch.isfinite(L_dev.grad).all()
    assert rhs_dev.grad is not None and torch.isfinite(rhs_dev.grad).all()
    torch.testing.assert_close(sol_dev.cpu(), sol_cpu.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(L_dev.grad.cpu(), L_cpu.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(rhs_dev.grad.cpu(), rhs_cpu.grad, rtol=1e-4, atol=1e-6)


def test_mps_safe_pinv_and_lstsq_float64_gradcheck(device):
    if device.type == "mps":
        pytest.skip("MPS does not support float64 gradcheck")
    from AI4AO.Utils import mps_safe_lstsq, mps_safe_pinv

    # Well-conditioned masked matrix (zeroed masked column) for float64 gradcheck
    A = torch.tensor(
        [
            [1.2, -0.4, 0.8, 0.0, -0.5, 0.9],
            [-0.3, 1.5, 0.2, 0.0, 0.7, -0.6],
            [0.4, 0.1, 1.3, 0.0, -0.8, 0.5],
        ],
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(mps_safe_pinv, (A,), eps=1e-6, atol=1e-5, rtol=1e-4)

    L = torch.randn(7, 3, device=device, dtype=torch.float64, requires_grad=True)
    rhs = torch.randn(7, 2, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mps_safe_lstsq, (L, rhs), eps=1e-6, atol=1e-5, rtol=1e-4)
