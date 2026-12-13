# Tasks

## 1. Shared WFS Backbone & Headless Calibrator Fixes

- [x] 1.1 Update `WFS` (`AI4AO/TorchPropagator.py`) with a subclass frame-size hook `_InitFrameSize(ParamsDict)` resolved prior to `detectorBinning` validation (`Ndet = Npix // detector_binning`), single-application `self.pupil` when `pupil=None` in `_PropagateSource` and `_BuildInteractionMatrix` (multiplicative `self.pupil * pupil` when `pupil` is passed), `work_dtype`-preserving `_SceneTilts`, and a smooth `softplus`-floored denominator in `AddNoiseToFrame`; guard `IPython.display` lazily inside `if live_plot:` blocks in `AI4AO/TwinCalibrator.py`, and verify existing `pytest tests/test_torch_propagator.py tests/test_pyramid_wfs.py tests/test_focal_plane_wfs.py tests/test_scene.py` pass
- [x] 1.2 Add analytical, low-SNR, headless-import, and double-precision `torch.autograd.gradcheck` (`float64`/`complex128`) tests in `tests/test_torch_propagator.py` and `tests/test_twin_calibrator.py` covering single-power smooth spider pupils (`pupil=None` vs external `ref_pupil`), extreme RON-dominated `AddNoiseToFrame` positivity and finite `opd.grad`, and `TwinCalibrator` execution with `IPython` blocked in `sys.modules`, and verify with `pytest tests/test_torch_propagator.py tests/test_twin_calibrator.py`

## 2. Atmosphere & Phase Dataset Pupil Support Fixes

- [x] 2.1 Update `CompressAtmosphere`, `RemovePiston`, and non-scintillated `batch["pupil"]` in `AI4AO/InfinitePhaseScreen.py` and `AI4AO/PhaseDataset.py` to mask OPD and `batch["pupil"]` by binary support `(self.pupil > 0)` while computing piston mean weighted by `self.pupil`, and verify seeded binary-pupil reproducibility tests pass via `pytest tests/test_infinite_phase_screen.py tests/test_phase_dataset.py`
- [x] 2.2 Add analytical unit tests in `tests/test_infinite_phase_screen.py` and `tests/test_phase_dataset.py` verifying that continuous `MakeSpiderPupil` apertures preserve unscaled linear-tilt OPD on all `pupil > 0` pixels, zero `pupil`-weighted mean piston, and single-power WFS amplitude in `wfs(batch["opd"], batch["pupil"])`, and verify with `pytest tests/test_infinite_phase_screen.py tests/test_phase_dataset.py`

## 3. Exact 4-GEMM Dirichlet MFT & Automatic Subaperture Chunking in ShackHartmannWFS

- [x] 3.1 Replace the `k x k` sub-pixel midpoint MFT and remove `mftOversample` in `AI4AO/ShackHartmannWFS.py` in favor of the cached achromatic `(n_eff, 2 * n_eff)` complex Nyquist MFT (`D^T @ u_sub @ D`), closed-form real `torch.sinc` Dirichlet pixel-integration matrix `G(s_wl)` (`G @ I_2n @ G^T`), straight-through non-negative floor, and automatic subaperture tile chunking within `_MAX_MFT_WORKSPACE_BYTES`, updating docstrings accordingly and verifying forward shapes and unit sums
- [x] 3.2 Update `tests/test_shack_hartmann_wfs.py` (removing `mftOversample` test cases) to add `float64` analytical trigonometric-polynomial pixel-integration benchmarks (`atol = 1e-12` at Nyquist and wide-FoV `sampling < 0.5`), forced multi-chunk vs single-chunk equivalence + autograd parity checks, masked/partially illuminated finite-gradient checks, and `float64`/`complex128` `torch.autograd.gradcheck` across `(opd, pupil, wavelength, wavelengthWeights, subapFoV, pixelScale)`, and verify with `pytest tests/test_shack_hartmann_wfs.py`

## 4. Mask-Edge OPD Extrapolation & Full WFS Backbone Integration in ShackHartmannWFS

- [x] 4.1 Implement vectorized 8-connected 1-pixel linear OPD extrapolation (`2 * P1 - P2`, fallback `P1`) onto strictly zero-amplitude (`amp == 0`) exterior pixels prior to resampling/`L_opd` upsampling in `AI4AO/ShackHartmannWFS.py`, and integrate `WFS` `_InitFrameSize`, `BinDetector`/`Ndet`, `extract_crop_base = N_mla / detector_binning`, binned `ExtractSlopes` (raising `ValueError` when `nPixPerSubap % detector_binning != 0`), `_Scene`/`_SceneTilts` (`AddCompanions`), single-power `self.pupil` when `pupil=None`, and `CalibrationConfig`/`ApplyCalibrationConfig`, verifying clean docstrings
- [x] 4.2 Add unit, finite-gradient, and `float64`/`complex128` `torch.autograd.gradcheck` tests in `tests/test_shack_hartmann_wfs.py`, `tests/test_frame_preprocess.py`, and `tests/test_differentiability.py` covering binary-mask rim tilt extrapolation under upsampling, `detectorBinning > 1` (both divisible and odd-straddling `nPixPerSubap`, `FramePreprocess` + `Trainer`, `TwinCalibrator`), differentiable `Companion` (`separation`, `angle`, `contrast`) propagation and `companions=False` calibration, and `SaveCalibration`/`LoadCalibration` round-trips, verifying all pass via `pytest tests/test_shack_hartmann_wfs.py tests/test_frame_preprocess.py tests/test_differentiability.py`

## 5. Tutorial Refresh & Full Suite Integration Verification

- [x] 5.1 Refresh `Tutorials/UltimateSubaru/UltimateSubaruTutorial.ipynb` and `Tutorials/UltimateSubaru/UltimateSubaru_params.py` to remove any `mftOversample` references and reflect exact Dirichlet MFT + single-power `MakeSpiderPupil` propagation, and run the full repository test suite (`pytest`) to confirm zero regressions across CPU/MPS/CUDA

## Workflow follow-up

- Sync and archive completed OpenSpec changes once `openspec validate` and the full `pytest` suite pass cleanly.
