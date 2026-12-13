# Proposal

## Why

Head-to-head physical benchmarking of `AI4AO` against `SPECULA` on `32x32` ULTIMATE-Subaru and `68x68` ELT MORFEO configurations exposed critical correctness, memory-scaling, and backbone-integration gaps on `feat/shwfs`: smooth pupil amplitudes (`MakeSpiderPupil`) are squared (`self.pupil ** 2`) whenever `pupil=None` or inside `BuildInteractionMatrix`, continuous `dataset.pupil` maps corrupt atmospheric OPD (`A * OPD`) and double-apodize frames in `Trainer`, sub-pixel midpoint MFT (`mftOversample`) incurs `6.5%–9.9%` 2D spot-shape error at `k = 2` while allocating `3–11 GB` on wide-FoV ELT grids (`k = 11`), and `ShackHartmannWFS` bypasses `TorchPropagator.WFS` plumbing for `AddCompanions`, `detectorBinning`, low-SNR noise normalization, and `CalibrationConfig`. Resolving all of these while keeping every optical path end-to-end $C^\infty$ differentiable (`float64`/`complex128` `gradcheck`-verified) prepares `ShackHartmannWFS` and its shared backbone touchpoints for a clean, idiomatic pull request into `main`.

## What Changes

- **Fix smooth-pupil amplitude squaring (`A^2`) and `A * OPD` wavefront corruption across backbone and datasets**:
  - Update `WFS._PropagateSource`, `WFS._BuildInteractionMatrix` (`AI4AO/TorchPropagator.py`), `ShackHartmannWFS.Propagator`, and `ShackHartmannWFS.BuildInteractionMatrix` (`AI4AO/ShackHartmannWFS.py`) so `pupil=None` applies `self.pupil` once, while an explicit `pupil` tensor multiplies `self.pupil * pupil` (preserving `TwinCalibrator.ref_pupil` and scintillated incoming amplitudes).
  - Update `InfinitePhaseScreen` (`AI4AO/InfinitePhaseScreen.py`) and `PhaseDataset` (`AI4AO/PhaseDataset.py`) `CompressAtmosphere` and `RemovePiston` to mask OPD by binary support `(self.pupil > 0)` while weighting piston mean by `self.pupil`, and emit binary support `(self.pupil > 0)` in `batch["pupil"]` when `Scintillation=False` so `Trainer` never squares smooth telescope pupils.
- **Replace midpoint MFT (`mftOversample`) with exact 4-GEMM Dirichlet MFT, edge-extrapolated upsampling, and automatic subaperture chunking**:
  - Replace sub-pixel `k x k` midpoint MFT in `ShackHartmannWFS` with a 2-GEMM achromatic `(n_eff, 2 * n_eff)` Nyquist MFT (`D^T @ u_sub @ D`) followed by 2 real analytical Fourier-domain Dirichlet pixel-integration GEMMs (`G(s_wl) @ I_2n @ G(s_wl)^T`) built via smooth `torch.sinc`, achieving machine-precision band-limited pixel integration (`~1e-15` in `float64`) without `k`-fold focal-grid inflation, and remove the branch-only `mftOversample` parameter.
  - Enforce non-negative detector intensities via a straight-through zero floor (`spots + (spots.clamp_min(0.0) - spots).detach()`) so forward outputs satisfy `frame >= 0` while preserving the exact linear $C^\infty$ Jacobian in `autograd`, and automatically chunk subaperture tiles whenever intermediate Nyquist workspace exceeds `~256 MB` (bounding `68x68` ELT memory).
  - Add 8-connected 1-pixel linear OPD extrapolation (`2 * P1 - P2`, fallback `P1`) into strictly zero-amplitude (`amp == 0`) exterior pixels prior to subaperture resampling / `L_opd` upsampling to eliminate binary-mask boundary phase cliffs without disturbing smooth `MakeSpiderPupil` gradients.
- **Unify `ShackHartmannWFS` with `TorchPropagator.WFS` contracts and harden runtime safety**:
  - Generalize `WFS.__init__` (`AI4AO/TorchPropagator.py`) with a frame-size hook so subclasses configure unbinned `Npix` prior to `detectorBinning` validation (`Ndet = Npix // detector_binning`), and wire `WFS.BinDetector`, `Ndet`, scaled `extract_crop_base = N_mla / detector_binning`, and binned `ExtractSlopes` (`nPixPerSubap % detectorBinning == 0`, raising `ValueError` when binning straddles odd subapertures) in `ShackHartmannWFS`.
  - Integrate `WFS._Scene` and `WFS._SceneTilts` (`AddCompanions` / `ClearCompanions`) into `ShackHartmannWFS` propagation and calibration (`BuildReferenceIntensity`, `BuildInteractionMatrix`) with full autograd support for companion `separation`, `angle`, and `contrast`, and align checkpoint persistence with `WFS.CalibrationConfig` / `ApplyCalibrationConfig`.
  - Add a smooth $C^\infty$ `softplus` positive denominator floor in `WFS.AddNoiseToFrame` (`AI4AO/TorchPropagator.py`) that preserves exact unit-sum (`1.0`) normalization at normal SNR while preventing sign flips or `1 / sum` blowup in extreme RON-dominated low-flux frames.
  - Guard `IPython.display` imports lazily inside `TwinCalibrator` (`AI4AO/TwinCalibrator.py`, imported only when `live_plot=True`) so `import AI4AO` succeeds in headless Python environments without `IPython`, and refresh `Tutorials/UltimateSubaru/UltimateSubaruTutorial.ipynb`.

## Capabilities

### New Capabilities
- `wfs-backbone`: Shared `TorchPropagator.WFS` contracts for single-application `self.pupil` vs multiplicative external `pupil` composition, subclass unbinned `Npix` and `detectorBinning` (`BinDetector`, `Ndet`) validation, smooth low-SNR `AddNoiseToFrame` normalization, and headless-safe `TwinCalibrator` importing.
- `atmosphere-phase-datasets`: Binary-support OPD masking, `self.pupil`-weighted piston removal, and non-scintillated binary `batch["pupil"]` emission in `InfinitePhaseScreen` and `PhaseDataset` for continuous/apodized telescope pupils.

### Modified Capabilities
- `shack-hartmann-wfs`: Replaces `mftOversample` midpoint MFT with exact 4-GEMM Dirichlet MFT + straight-through zero floor + automatic subaperture chunking, adds 8-connected 1-pixel `amp == 0` OPD edge extrapolation before upsampling, enforces single-application `self.pupil` when `pupil=None`, and integrates `WFS` `AddCompanions`, `detectorBinning` (`BinDetector`, `Ndet`, `FramePreprocess`, `ExtractSlopes`), and `CalibrationConfig` persistence.

## Impact

- **Core optical & dataset modules**: `AI4AO/ShackHartmannWFS.py`, `AI4AO/TorchPropagator.py`, `AI4AO/InfinitePhaseScreen.py`, `AI4AO/PhaseDataset.py`, `AI4AO/TwinCalibrator.py`.
- **Tutorials & test suite**: `Tutorials/UltimateSubaru/UltimateSubaruTutorial.ipynb`, `Tutorials/UltimateSubaru/UltimateSubaru_params.py`, `tests/test_shack_hartmann_wfs.py`, `tests/test_torch_propagator.py`, `tests/test_infinite_phase_screen.py`, `tests/test_phase_dataset.py`, `tests/test_twin_calibrator.py`, `tests/test_scene.py`, `tests/test_differentiability.py`.
- **Public API compatibility**: All `main`-branch APIs across `WFS`, `PyramidWFS`, `ZernikeWFS`, `FocalPlaneWFS`, `FramePreprocess`, `TwinCalibrator`, `Trainer`, `InfinitePhaseScreen`, and `PhaseDataset` remain 100% backward-compatible; only the unmerged `feat/shwfs`-local `mftOversample` key is removed in favor of parameter-free exact Dirichlet MFT.
