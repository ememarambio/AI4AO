"""Tests for AI4AO.FramePreprocess.

FramePreprocess's `wfs` constructor argument is duck-typed -- only
`wfs.pupil_centers` and `wfs.Nres` (the pupil size) are read -- so most tests
here use a trivial stub object instead of a real PyramidWFS/ZernikeWFS.
"""
import numpy as np
import pytest
import torch

from AI4AO.FramePreprocess import FramePreprocess


class _StubWFS:
    def __init__(self, pupil_centers, Nres=12):
        self.pupil_centers = np.asarray(pupil_centers)
        self.Nres = Nres


def _make_preprocessor(tiny_preprocess_params, device, centers=((10, 10), (20, 20), (30, 15))):
    wfs = _StubWFS(centers)
    return FramePreprocess(tiny_preprocess_params(), wfs, device), wfs


def test_get_training_pupils_shape_and_determinism(tiny_preprocess_params, device):
    fp, wfs = _make_preprocessor(tiny_preprocess_params, device)
    C = wfs.pupil_centers.shape[0]
    images = torch.randn(2, 40, 40, device=device)

    torch.manual_seed(1)
    patches_a = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)
    torch.manual_seed(999)  # different RNG state -- must not matter, no noise involved
    patches_b = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)

    assert patches_a.shape == (2, C, fp.Nout, fp.Nout)
    assert torch.equal(patches_a, patches_b)


def test_get_training_pupils_noise_changes_output(tiny_preprocess_params, device):
    # centerNoise/pupilSizeNoise default to 0 in the shared fixture (so most
    # tests are exactly deterministic); this test needs actual jitter magnitude.
    params = tiny_preprocess_params(centerNoise=2.0, pupilSizeNoise=0.1)
    wfs = _StubWFS([(10, 10), (20, 20), (30, 15)])
    fp = FramePreprocess(params, wfs, device)
    images = torch.randn(2, 40, 40, device=device)

    torch.manual_seed(1)
    patches_a = fp.GetTrainingPupils(images, add_position_noise=True, add_size_noise=True)
    torch.manual_seed(2)
    patches_b = fp.GetTrainingPupils(images, add_position_noise=True, add_size_noise=True)

    assert not torch.equal(patches_a, patches_b)


def test_reference_defaults_before_process_reference(tiny_preprocess_params, device):
    fp, _ = _make_preprocessor(tiny_preprocess_params, device)
    assert fp.reference == 1.0
    assert fp.normalization == 1.0


def test_process_reference_then_process_frame(tiny_preprocess_params, device):
    fp, wfs = _make_preprocessor(tiny_preprocess_params, device)
    C = wfs.pupil_centers.shape[0]

    reference_frame = torch.rand(40, 40, device=device)
    fp.ProcessReference(reference_frame)

    assert torch.is_tensor(fp.reference)
    assert fp.reference.shape == (1, C, fp.Nout, fp.Nout)

    frames = torch.rand(3, 40, 40, device=device)
    processed = fp.ProcessFrame(frames, add_pupil_noise=False)
    assert processed.shape == (3, C, fp.Nout, fp.Nout)
    assert torch.isfinite(processed).all()

    # Processing the reference frame itself should come back close to zero
    # once reference-subtracted (before normalization-driven amplification).
    self_processed = fp.ProcessFrame(reference_frame.unsqueeze(0), add_pupil_noise=False)
    assert torch.allclose(self_processed, torch.zeros_like(self_processed), atol=1e-4)


def test_substract_reference_flag_changes_behavior(tiny_preprocess_params, device):
    wfsParams_sub = tiny_preprocess_params(subtractReference=True)
    wfsParams_nosub = tiny_preprocess_params(subtractReference=False)

    wfs = _StubWFS([(20, 20)])
    fp_sub = FramePreprocess(wfsParams_sub, wfs, device)
    fp_nosub = FramePreprocess(wfsParams_nosub, wfs, device)

    reference_frame = torch.rand(40, 40, device=device)
    fp_sub.ProcessReference(reference_frame)
    fp_nosub.ProcessReference(reference_frame)

    frames = torch.rand(2, 40, 40, device=device)
    out_sub = fp_sub.ProcessFrame(frames, add_pupil_noise=False)
    out_nosub = fp_nosub.ProcessFrame(frames, add_pupil_noise=False)

    assert not torch.allclose(out_sub, out_nosub)


def test_frame_preprocess_shack_hartmann_extract_crop_base_and_regression(
    tiny_sh_wfs_params, tiny_wfs_params, tiny_zernike_wfs_params, tiny_preprocess_params, device
):
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.ShackHartmannWFS import ShackHartmannWFS
    from AI4AO.ZernikeWFS import ZernikeWFS

    # Shack-Hartmann: N_mla = nSubap * nPixPerSubap = 24 != Nres = 16
    sh_params = tiny_sh_wfs_params(
        n_subap=4,
        n_pix_per_subap=6,
        n_res=16,
        Npix=32,
    )
    sh_pp = tiny_preprocess_params(extractPad=2, binFactor=2)
    sh_wfs = ShackHartmannWFS(sh_params, device).eval()
    fp_sh = FramePreprocess(sh_pp, sh_wfs, device)
    assert fp_sh.Ncrop == 4 * 6 + 2 * 2
    assert fp_sh.Nout == (4 * 6 + 2 * 2) // 2

    fp_sh.ProcessReference(sh_wfs.reference_intensity)
    opd = 30e-9 * torch.randn(3, 16, 16, device=device)
    with torch.no_grad():
        frames = sh_wfs(opd)
        processed = fp_sh.ProcessFrame(frames, add_pupil_noise=False)
    assert processed.shape == (3, 1, fp_sh.Nout, fp_sh.Nout)
    assert torch.isfinite(processed).all()

    # PyramidWFS, ZernikeWFS, and _StubWFS must remain unchanged (Ncrop = Nres + pad)
    pp = tiny_preprocess_params()
    pyr_params = tiny_wfs_params()
    pyr_wfs = PyramidWFS(pyr_params, device).eval()
    fp_pyr = FramePreprocess(pp, pyr_wfs, device)
    assert not hasattr(pyr_wfs, "extract_crop_base")
    assert fp_pyr.Ncrop == pyr_params["Nres"] + pp["extractPad"] * pp["binFactor"]

    zwfs_params = tiny_zernike_wfs_params()
    zwfs = ZernikeWFS(zwfs_params, device).eval()
    fp_z = FramePreprocess(pp, zwfs, device)
    assert not hasattr(zwfs, "extract_crop_base")
    assert fp_z.Ncrop == zwfs_params["Nres"] + pp["extractPad"] * pp["binFactor"]

    stub = _StubWFS([(10, 10)], Nres=pyr_params["Nres"])
    fp_stub = FramePreprocess(pp, stub, device)
    assert fp_stub.Ncrop == pyr_params["Nres"] + pp["extractPad"] * pp["binFactor"]


# ---------------------------------------------------------------------------
# PreprocessParams layout and exact binning (Ideas/27, RepoReview 2026-12-01 PHY-8)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_binning_sums_blocks_so_white_noise_std_is_b(tiny_preprocess_params, device, b):
    wfs = _StubWFS([(60, 60)], Nres=96)
    fp = FramePreprocess(tiny_preprocess_params(binFactor=b, extractPad=0), wfs, device)
    torch.manual_seed(0)
    images = torch.randn(64, 120, 120, device=device)
    binned = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False) * b ** 2
    assert fp.Nout == 96 // b
    assert float(binned.std()) == pytest.approx(b, rel=0.03)


def test_binning_matches_an_explicit_block_sum(tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)], Nres=12)
    fp1 = FramePreprocess(tiny_preprocess_params(binFactor=1, extractPad=4), wfs, device)
    fp2 = FramePreprocess(tiny_preprocess_params(binFactor=2, extractPad=2), wfs, device)
    images = torch.rand(2, 40, 40, device=device)
    full = fp1.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)   # 16 x 16
    binned = fp2.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False) * 4
    torch.testing.assert_close(binned, full.reshape(2, 1, 8, 2, 8, 2).sum(dim=(3, 5)))


def test_pupil_size_comes_from_the_wfs_detector(tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)], Nres=24)
    wfs.detector_binning = 2
    assert FramePreprocess(tiny_preprocess_params(extractPad=4), wfs, device).Ncrop == 16


def test_old_layout_and_wfs_params_are_refused(tiny_wfs_params, tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)])
    with pytest.raises(ValueError, match="not WFSParams"):
        FramePreprocess(tiny_wfs_params(), wfs, device)
    with pytest.raises(ValueError, match="'Center_noise' -> PreprocessParams"):
        FramePreprocess(dict(tiny_preprocess_params(), Center_noise=2), wfs, device)


def test_bench_preprocessing_bins_like_the_training_path(tiny_preprocess_params, device):
    from AI4AO.DAO_Utils import FramePreprocess as BenchPreprocess
    params = tiny_preprocess_params(binFactor=2, extractPad=2, subtractReference=True)
    bench = BenchPreprocess(params, 12, np.array([[20, 20], [10, 30]]))
    train = FramePreprocess(params, _StubWFS([(20, 20), (10, 30)]), device)
    frame = np.random.default_rng(0).random((40, 40)).astype(np.float32)
    out_bench = bench.GetPupils(frame)
    out_train = train.GetTrainingPupils(torch.as_tensor(frame, device=device)[None], False, False)[0] * 4
    assert out_bench.shape == (2, train.Nout, train.Nout)
    np.testing.assert_allclose(out_bench, out_train.cpu().numpy(), rtol=1e-5, atol=1e-5)


def test_frame_preprocess_and_trainer_binned_shack_hartmann(
    tiny_sh_wfs_params,
    tiny_preprocess_params,
    tiny_atmos_params,
    tiny_loop_params,
    tiny_dm_params,
    device,
):
    """With detectorBinning > 1 on ShackHartmannWFS, FramePreprocess crops around
    binned pupil_centers using extract_crop_base = N_mla / detectorBinning and
    Trainer executes a closed-loop CNN training step with finite non-zero gradients."""
    import torch.nn as nn
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.PhaseDataset import PhaseDataset
    from AI4AO.ShackHartmannWFS import ShackHartmannWFS
    from AI4AO.Trainer import Trainer

    sh_params = tiny_sh_wfs_params(
        n_subap=4,
        n_pix_per_subap=8,
        n_res=16,
        Npix=40,
        detectorBinning=2,
    )
    wfs = ShackHartmannWFS(sh_params, device).eval()
    assert wfs.Npix == 40 and wfs.Ndet == 20
    assert wfs.extract_crop_base == 16
    np.testing.assert_allclose(wfs.pupil_centers, np.array([[10.0, 10.0]]))

    pp = tiny_preprocess_params(extractPad=2, binFactor=1)
    fp = FramePreprocess(pp, wfs, device)
    assert fp.Ncrop == 16 + 2
    assert fp.Nout == 18
    fp.ProcessReference(wfs.reference_intensity)

    opd = 35e-9 * torch.randn(3, 16, 16, device=device)
    with torch.no_grad():
        processed = fp.ProcessFrame(wfs(opd), add_pupil_noise=False)
    assert processed.shape == (3, 1, 18, 18)
    assert torch.isfinite(processed).all()

    # Closed-loop 1-step CNN reconstructor training via Trainer
    dm = DeformableMirror(sh_params, tiny_dm_params, device).eval()
    M2C = dm.MakeZernikeM2C()
    n_modes = M2C.shape[1]
    dataset = PhaseDataset(
        sh_params,
        dict(tiny_atmos_params, Nphases=2),
        tiny_loop_params,
        tiny_dm_params,
        device,
    )

    class _TinyCNN(nn.Module):
        def __init__(self, n_pix, n_out):
            super().__init__()
            self.conv = nn.Conv2d(1, 4, kernel_size=3, padding=1)
            self.head = nn.Linear(4 * n_pix * n_pix, n_out)

        def forward(self, x):
            h = torch.relu(self.conv(x))
            return self.head(h.flatten(start_dim=1))

    from AI4AO.LossFunctions import LogResidualVarianceLoss
    from AI4AO.Trainer import Recipe, Trainer

    model = _TinyCNN(fp.Nout, n_modes).to(device)
    before = [p.detach().clone() for p in model.parameters()]
    loss_fn = LogResidualVarianceLoss(dataset.pupil, dataset.wavelength)
    trainer = Trainer(wfs, fp, dm, M2C, phaseReconstructor=model, dataset=dataset, loss=loss_fn)
    losses, _ = trainer.train(
        training_steps=2,
        closed_loop_iterations=2,
        recipe=Recipe(lr=1e-3, schedule="constant"),
        track_ideal=False,
    )
    assert losses.numel() == 1 and torch.isfinite(losses).all()

    moved = False
    for b, p in zip(before, model.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        if not torch.equal(b, p.detach()):
            moved = True
    assert moved
