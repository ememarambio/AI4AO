"""
Tests for AI4AO.PhaseDataset: the standalone PSD/Zernike helper functions
(pure, deterministic) plus the PhaseDataset class itself.

Note: PhaseDataset.__getitem__ is only valid for strictly sequential
idx=0,1,2,... access (idx==0 draws new random atmosphere parameters and
resets internal state, idx==1 computes a wind-translation kernel that later
indices reuse) -- it is not a conventional random-access Dataset, so every
test below that touches a dataset instance iterates from idx=0.
"""
import numpy as np
import pytest
import torch

from AI4AO.PhaseDataset import (
    Zernike,
    GetSpatialFrequencies,
    GetAtmospherePSD,
    GetFittingPSD,
    openLoopTransferFunction,
    closedLoopTransferFunction,
    GetTemporalErrorPSD,
    PhaseDataset,
)


def _make_circular_pupil(n):
    x = torch.linspace(-n / 2, n / 2, n)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    return (xx ** 2 + yy ** 2) <= ((n + 1) / 2) ** 2


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

def test_zernike_shapes_and_normalization():
    pupil = _make_circular_pupil(16)
    n_pupil_pix = int(pupil.sum().item())
    j = 5

    out, out_full_res = Zernike(pupil, j=j)

    assert out.shape == (j, n_pupil_pix, )
    assert out_full_res.shape == (j, 16, 16)

    for k in range(j):
        assert torch.allclose(out[k].mean(), torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(out[k].std(), torch.tensor(1.0), atol=1e-4)

    outside_pupil = ~pupil
    assert torch.all(out_full_res[:, outside_pupil] == 0)


def test_get_spatial_frequencies():
    D = 2.0
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(D, resolution, device="cpu")

    assert dF == 1 / D
    assert fx.shape == (resolution, resolution)
    assert fy.shape == (resolution, resolution)
    # fx varies along axis 0 (rows), constant along axis 1 for a plain meshgrid
    assert torch.allclose(fx[:, 0], fx[:, 1])


def test_get_atmosphere_psd_center_pixel_zeroed():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)
    fsqr = fx ** 2 + fy ** 2

    psd = GetAtmospherePSD(fsqr, dF, r0=0.1, L0=25.0, f_slope=11.0 / 6.0)

    assert psd.shape == fsqr.shape
    assert psd[resolution // 2, resolution // 2] == 0
    assert torch.all(psd >= 0)


def test_get_fitting_psd_shape_and_dtype():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)

    high_pass = GetFittingPSD(fx, fy, dF, D=1.0, Nactuator=4, levelOfCorrection=1.0)

    assert high_pass.shape == fx.shape


def test_closed_loop_is_one_over_one_plus_open_loop():
    freq = torch.linspace(1.0, 100.0, 10)
    open_tf = openLoopTransferFunction(freq, ao_freq=500.0, ki=0.3, leak=0.95, nb_frame_delay=1.0)
    closed_tf = closedLoopTransferFunction(freq, ao_freq=500.0, ki=0.3, leak=0.95, nb_frame_delay=1.0)

    assert torch.allclose(closed_tf, 1 / (1 + open_tf))


def test_get_temporal_error_psd_nonnegative():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)

    etf = GetTemporalErrorPSD(
        fx, fy, freq=500.0, ki=0.3, leak=0.95, delayFrames=1.0,
        windSpeedVector_x=2.0, windSpeedVector_y=1.0,
    )

    assert etf.shape == fx.shape
    assert torch.all(etf >= 0)


# ---------------------------------------------------------------------------
# PhaseDataset
# ---------------------------------------------------------------------------

def test_remove_piston_zeroes_pupil_mean(phase_dataset, device):
    opd_map = torch.randn(3, phase_dataset.Nres, phase_dataset.Nres, device=device)
    pistoned = phase_dataset.RemovePiston(opd_map)

    mask = phase_dataset.pupil.unsqueeze(0)
    mean_after = (pistoned * mask).sum(dim=(-2, -1)) / phase_dataset.pupilSum
    assert torch.allclose(mean_after, torch.zeros_like(mean_after), atol=1e-5)


def test_getitem_sequential_contract(phase_dataset, tiny_atmos_params):
    Nphases = tiny_atmos_params["Nphases"]
    Nres = phase_dataset.Nres
    n_layers = phase_dataset.nLayers

    for idx in range(3):
        sample = phase_dataset[idx]

        assert sample["opd"].shape == (Nphases, Nres, Nres)
        assert sample["pupil"].shape == (Nphases, Nres, Nres)
        assert sample["nphotons"].shape == (Nphases, 1, 1)
        assert sample["ron"].shape == (Nphases, 1, 1)
        assert sample["r0"].shape == (Nphases,)
        assert sample["wind"].shape == (2, n_layers, Nphases)
        assert sample["fractional_r0"].shape == (n_layers, Nphases)
        assert sample["loop_gain"].shape == (Nphases, 1)
        assert sample["loop_leak"].shape == (Nphases, 1)

        assert torch.isfinite(sample["opd"]).all()


def test_seeded_construction_is_reproducible(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    np.random.seed(42)
    torch.manual_seed(42)
    ds1 = PhaseDataset(tiny_wfs_params(), tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    sample1 = ds1[0]

    np.random.seed(42)
    torch.manual_seed(42)
    ds2 = PhaseDataset(tiny_wfs_params(), tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    sample2 = ds2[0]

    assert torch.allclose(sample1["opd"], sample2["opd"])
    assert torch.allclose(sample1["r0"], sample2["r0"])


def test_construction_draws_no_random_numbers(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    # a range with several values: NumPy's randint draws nothing when it has only one
    PhaseDataset(tiny_wfs_params(), dict(tiny_atmos_params, Layers=[1, 6]), tiny_loop_params,
                 tiny_dm_params, device)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), np_state))


def test_torch_seed_alone_reproduces_a_sequence(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """Seeding torch right before dataset[0] fixes everything, including the number of
    layers, whatever the NumPy state and whatever was drawn since construction."""
    atmos_params = dict(tiny_atmos_params, Layers=[1, 6])
    runs = []
    for np_seed in (1, 2):
        np.random.seed(np_seed)
        ds = PhaseDataset(tiny_wfs_params(), atmos_params, tiny_loop_params, tiny_dm_params, device)
        torch.rand(10)  # unrelated draws between construction and seeding
        torch.manual_seed(7)
        runs.append([ds[i] for i in range(3)])
    for a, b in zip(*runs):
        assert a["fractional_r0"].shape == b["fractional_r0"].shape
        assert torch.equal(a["opd"], b["opd"])
        assert torch.equal(a["r0"], b["r0"])


def test_build_atmosphere_psd_scales_with_reference_wavelength(phase_dataset):
    """The Kolmogorov phase PSD (rad^2, quoted at referenceWavelength) is
    rescaled into an OPD PSD (m^2) by (referenceWavelength / 2*pi)**2, so
    doubling referenceWavelength must quadruple the returned PSD."""
    phase_dataset.DrawRandomParameters()
    total_psd_1, _ = phase_dataset.BuildAtmospherePSD()

    phase_dataset.referenceWavelength = phase_dataset.referenceWavelength * 2
    total_psd_2, _ = phase_dataset.BuildAtmospherePSD()

    nonzero = total_psd_1 != 0
    ratio = total_psd_2[nonzero] / total_psd_1[nonzero]
    assert torch.allclose(ratio, torch.full_like(ratio, 4.0), rtol=1e-4)


def test_batch_includes_l0_and_level_of_correction(phase_dataset, tiny_atmos_params):
    Nphases = tiny_atmos_params["Nphases"]
    sample = phase_dataset[0]
    assert sample["L0"].shape == (Nphases,)
    assert sample["level_of_correction"].shape == (Nphases, 1)
    assert torch.equal(sample["L0"], phase_dataset.L0.reshape(-1))


@pytest.mark.parametrize("scintillation", [False, True])
@pytest.mark.parametrize("closed_loop", [False, True])
def test_odd_nres_is_supported(tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params,
                               device, closed_loop, scintillation):
    """CompressAtmosphere (and the scintillation pupil) used to crop
    N//2 - Nres//2 : N//2 + Nres//2, i.e. Nres - 1 pixels for odd Nres."""
    wfs_params = tiny_wfs_params()
    wfs_params["Nres"] = 13
    atmos_params = dict(tiny_atmos_params, Scintillation=scintillation)
    dataset = PhaseDataset(wfs_params, atmos_params, tiny_loop_params, tiny_dm_params, device)
    dataset.generateClosedLoop = closed_loop
    for idx in range(2):
        sample = dataset[idx]
        assert sample["opd"].shape == (tiny_atmos_params["Nphases"], 13, 13)
        assert sample["pupil"].shape == (tiny_atmos_params["Nphases"], 13, 13)
        assert torch.isfinite(sample["opd"]).all()


def test_non_sequential_index_is_translated(phase_dataset):
    """ds[5] right after ds[0] is the atmosphere 5 frames later, as when every
    index in between is visited (RepoReview 2026-12-01 PHY-19)."""
    first = phase_dataset[0]["opd"].clone()
    jumped = phase_dataset[5]["opd"].clone()
    for idx in range(1, 6):   # same draw: only idx 0 redraws
        sequential = phase_dataset[idx]["opd"]
    assert not torch.equal(jumped, first)
    assert torch.equal(jumped, sequential)


def test_new_draw_rebuilds_the_wind_phasor(phase_dataset):
    phase_dataset[0]
    phase_dataset[1]
    wind_before = phase_dataset.windSpeedVector_x.clone()
    phasor_before = phase_dataset.translationPhase
    phase_dataset[0]          # new draw: new winds, phasor rebuilt on the next idx > 0
    assert phase_dataset.translationPhase is None
    phase_dataset[1]
    assert not torch.equal(phase_dataset.windSpeedVector_x, wind_before)
    assert not torch.equal(phase_dataset.translationPhase, phasor_before)


# ---------------------------------------------------------------------------
# Continuous spidered pupil support: unscaled OPD, weighted piston, binary batch["pupil"]
# ---------------------------------------------------------------------------

def test_continuous_spider_pupil_preserves_unscaled_tilt_and_zero_weighted_piston(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """CompressAtmosphere and RemovePiston mask OPD strictly by binary support
    (A > 0) without scaling active OPD values by fractional 0 < A < 1, while
    subtracting the A-weighted mean piston across active support pixels."""
    from AI4AO.PSD import CenterCrop
    from AI4AO.Utils import MakeSpiderPupil

    Nres = 32
    D = 8.0
    wfs_params = dict(tiny_wfs_params(), Nres=Nres, D=D)
    atmos_params = dict(tiny_atmos_params, Nphases=3, Layers=[1, 2], Scintillation=False)
    ds = PhaseDataset(wfs_params, atmos_params, tiny_loop_params, tiny_dm_params, device)

    A = MakeSpiderPupil(
        Nres,
        device=device,
        D=D,
        D_sec=2.4,
        shift_x=0.25,
        spider_angles=(45.0, 135.0, 225.0, 315.0),
        spider_widths=0.35,
        tau=0.12,
    )
    assert ((A > 0) & (A < 1)).any()
    assert (A == 0).any()
    ds.pupil = A
    assert torch.allclose(ds.pupilSum, A.sum())

    # Build a pure linear x-tilt on PhaseDataset's 2 * Nres torus grid.
    n_torus = 2 * Nres
    x_torus = (torch.arange(n_torus, device=device, dtype=torch.float32) - (n_torus - 1) / 2.0) * (D / Nres)
    _, xx_torus = torch.meshgrid(x_torus, x_torus, indexing="ij")
    slopes = torch.tensor([1.5e-7, -2.2e-7, 0.9e-7], device=device, dtype=torch.float32).view(3, 1, 1)
    offsets = torch.tensor([1.1e-7, -0.7e-7, 2.0e-7], device=device, dtype=torch.float32).view(3, 1, 1)
    T_torus = offsets + slopes * xx_torus.unsqueeze(0)  # (B, 64, 64) in meters
    T = CenterCrop(T_torus, Nres)  # (B, 32, 32) cropped linear tilt in meters
    t_max = float(T.abs().max().item())

    ds.nLayers = 1
    ds.layeredOPD = T_torus.unsqueeze(0)  # (1, B, 64, 64)
    opd = ds.CompressAtmosphere()

    mean_A = (T * A).sum(dim=(-2, -1), keepdim=True) / A.sum()
    expected_active = (T - mean_A)[:, A > 0]
    torch.testing.assert_close(
        opd[:, A > 0], expected_active, rtol=0.0, atol=1e-7 * t_max
    )

    weighted_mean = (opd * A).sum(dim=(-2, -1)) / A.sum()
    torch.testing.assert_close(
        weighted_mean, torch.zeros_like(weighted_mean), rtol=0.0, atol=1e-6 * t_max
    )
    assert torch.all(opd[:, A == 0] == 0.0)

    pistoned = ds.RemovePiston(T)
    torch.testing.assert_close(pistoned, opd, rtol=0.0, atol=1e-7 * t_max)

    with pytest.raises(ValueError, match="shape"):
        ds.SetPupil(torch.ones(Nres + 1, Nres, device=device))
    with pytest.raises(ValueError, match="non-negative"):
        ds.SetPupil(torch.full((Nres, Nres), -0.1, device=device))
    with pytest.raises(ValueError, match="positive total transmission"):
        ds.SetPupil(torch.zeros(Nres, Nres, device=device))
    with pytest.raises(ValueError, match="real-valued"):
        ds.SetPupil(np.ones((Nres, Nres), dtype=np.complex128))
    with pytest.raises(ValueError, match="real-valued"):
        ds.SetPupil(torch.ones(Nres, Nres, dtype=torch.complex64))

    # Zernike(A, j=5) on a continuous MakeSpiderPupil must allocate over active (A > 0) support.
    z_compact, z_full = Zernike(A, j=5)
    assert z_compact.shape == (5, int((A > 0).sum().item()))
    assert z_full.shape == (5, Nres, Nres)
    assert torch.isfinite(z_compact).all() and torch.isfinite(z_full).all()
    assert torch.all(z_full[:, A == 0] == 0.0)


def test_seeded_binary_pupil_three_batches_reproducibility(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """Two identically seeded PhaseDataset instances with default binary circular
    pupils (Nres=16, D=1.0 m) produce finite, zero-outside, zero-mean, bit-for-bit
    identical OPD and pupil batches across three consecutive frames."""
    wfs_params = dict(tiny_wfs_params(), Nres=16, D=1.0)
    atmos_params = dict(tiny_atmos_params, Scintillation=False)

    runs = []
    for _ in range(2):
        torch.manual_seed(1234)
        ds = PhaseDataset(wfs_params, atmos_params, tiny_loop_params, tiny_dm_params, device)
        batches = [ds[idx] for idx in range(3)]
        runs.append((ds, batches))

    (ds1, batches1), (_, batches2) = runs
    outside = ~ds1.pupil.bool()
    for b1, b2 in zip(batches1, batches2):
        assert torch.isfinite(b1["opd"]).all()
        assert torch.all(b1["opd"][:, outside] == 0.0)
        mean = (b1["opd"] * ds1.pupil).sum(dim=(-2, -1)) / ds1.pupilSum
        assert torch.allclose(
            mean, torch.zeros_like(mean), atol=1e-5 * float(b1["opd"].abs().max().item())
        )
        assert torch.equal(b1["opd"], b2["opd"])
        assert torch.equal(b1["pupil"], b2["pupil"])


def test_non_scintillated_batch_pupil_binary_support_applies_smooth_wfs_pupil_once(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """With Scintillation=False and continuous MakeSpiderPupil A (16, 16),
    batch['pupil'] emits binary {0.0, 1.0} matching (A > 0) so wfs(opd, pupil)
    matches wfs(opd) without squaring A."""
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.Utils import MakeSpiderPupil

    Nres = 16
    wfs_params = dict(
        tiny_wfs_params(),
        Nres=Nres,
        D=8.0,
        sampling=2.0,
        useNoise=False,
        centralObstruction=0.0,
        Modulation=0.0,
    )
    atmos_params = dict(tiny_atmos_params, Scintillation=False)
    A = MakeSpiderPupil(
        Nres,
        device=device,
        D=8.0,
        D_sec=2.4,
        spider_angles=(45.0, 135.0, 225.0, 315.0),
        spider_widths=0.35,
        tau=0.2,
    )
    assert ((A > 0) & (A < 1)).any()

    ds = PhaseDataset(wfs_params, atmos_params, tiny_loop_params, tiny_dm_params, device)
    ds.SetPupil(A)
    batch = ds[0]

    pupil_batch = batch["pupil"]
    assert torch.all((pupil_batch == 0.0) | (pupil_batch == 1.0))
    assert torch.equal(pupil_batch > 0, (A > 0).unsqueeze(0).expand_as(pupil_batch))

    for sensor in (
        PyramidWFS(wfs_params, device).eval(),
        FocalPlaneWFS(wfs_params, device, sampling=2.0, fov=None).eval(),
    ):
        sensor.SetPupil(A)
        with torch.no_grad():
            frame_with_batch_pupil = sensor(batch["opd"], batch["pupil"])
            frame_default_pupil = sensor(batch["opd"])
            frame_double_apodized = sensor(
                batch["opd"], A.unsqueeze(0).expand_as(batch["pupil"])
            )
        torch.testing.assert_close(
            frame_with_batch_pupil, frame_default_pupil, rtol=0.0, atol=1e-6
        )
        assert not torch.allclose(frame_with_batch_pupil, frame_double_apodized, atol=1e-4)

    # NumPy float64 and float64 tensor pupils emit float32 batch["pupil"] matching
    # batch["opd"].dtype so WFS -> FramePreprocess never hits Double vs Float errors.
    from AI4AO.FramePreprocess import FramePreprocess

    pyr = PyramidWFS(wfs_params, device).eval()
    pyr.SetPupil(A)
    fp = FramePreprocess(
        {
            "subtractReference": True,
            "binFactor": 1,
            "centerNoise": 0.0,
            "extractPad": 2,
            "pupilSizeNoise": 0.0,
        },
        pyr,
        device,
    )
    fp.ProcessReference(pyr.reference_intensity)

    for custom_pupil in (np.ones((Nres, Nres), dtype=np.float64), A.detach().cpu().double()):
        ds.SetPupil(custom_pupil)
        b = ds[0]
        assert b["pupil"].dtype == b["opd"].dtype == torch.float32
        processed = fp.ProcessFrame(pyr(b["opd"], b["pupil"]), add_pupil_noise=False)
        assert processed.dtype == torch.float32 and torch.isfinite(processed).all()
