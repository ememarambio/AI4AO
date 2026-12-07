# Tasks

## 1. Core Subaperture Grid and Batched FFT Spot Propagation

- [x] 1.1 Create `AI4AO/ShackHartmannWFS.py` (`ShackHartmannWFS` subclassing `WFS`, `SHWFS` alias, exported in `AI4AO/__init__.py` and `tests/conftest.py` fixtures) with hybrid `WFSParams` parsing (`nSubap`, `nPixPerSubap`, `sampling`, optional `Npix` and `f_lenslet`/`pixelSize`), `valid_subaps` (`lightThreshold` or explicit mask), `register_buffer` grids, dynamic `float64`/`complex128` dtype preservation, and differentiable bilinear resampling when `Nres % nSubap != 0`; verify configuration, shapes, and `f_lenslet`/`pixelSize` equivalence via `pytest tests/test_shack_hartmann_wfs.py -k "config or non_divisible"`.
- [x] 1.2 Implement vectorized batched `torch.fft.fft2` subaperture propagation, summed-area-table symmetric spot resampling anchored at `(M - 1) / 2`, polychromatic `ChromaticRatio` scaling, `spotCrosstalk` (`False` isolated tiles vs `True` `2x`-FoV overlap-add), and detector flux/noise normalization returning `(B, Npix, Npix)` frames, including class/method docstrings; verify unit-sum frames, even/odd spot symmetry, polychromatic achromaticity, and crosstalk spillover via analytical tests in `pytest tests/test_shack_hartmann_wfs.py -k "frame or polychromatic or crosstalk"`.
- [x] 1.3 Pair 2D frame propagation with double-precision (`float64`/`complex128`) `torch.autograd.gradcheck` and masked/partially illuminated pupil `non-NaN` gradient tests (covering divisible and non-divisible `Nres`, `spotCrosstalk`, and polychromatic `wavelength`) in `tests/test_shack_hartmann_wfs.py` and `tests/test_differentiability.py`, verifying `pytest tests/test_shack_hartmann_wfs.py tests/test_differentiability.py -k "frame"` passes.

## 2. Stateless Differentiable Slope Helpers and Full-Frame Linear Reconstruction

- [x] 2.1 Implement stateless `ExtractSlopes(frame)`, `GetSlopes(opd, pupil=None, subtract_reference=False)`, and `PackSlopes`/`UnpackSlopes` (`(B, 2, nSubap, nSubap) <-> (B, 2 * nValidSubap)`), with optional `softplus` thresholding, Gaussian windowing, and `safe_flux` zero-flux guards; verify zero flat-wavefront centroids (`atol = 1e-5`), analytical pure-tilt spot shifts (`rtol = 0.05`), and 1D pack/unpack round-trips via `pytest tests/test_shack_hartmann_wfs.py -k "slopes or tilt or pack"`.
- [x] 2.2 Implement linear-regime `BuildInteractionMatrix` poke scaling (`delta`) on `ShackHartmannWFS` so full-frame `(Nmodes, Npix, Npix)` `BuildReconstructionMatrix` and `GetReconstructedOPD` work accurately on both meter-scaled DM modes and unit-RMS Zernike modes; verify modal reconstruction accuracy via `pytest tests/test_shack_hartmann_wfs.py -k "reconstruction"`.
- [x] 2.3 Pair `ExtractSlopes` and `GetSlopes` (both linear CoG and `softplus`-thresholded CoG) with `float64`/`complex128` `torch.autograd.gradcheck` and annular/half-occluded pupil `non-NaN` gradient tests in `tests/test_shack_hartmann_wfs.py` and `tests/test_differentiability.py`, verifying `pytest tests/test_shack_hartmann_wfs.py tests/test_differentiability.py -k "slopes"` passes.

## 3. Learnable MLA-to-Detector Misregistration and Subaperture Aberrations

- [x] 3.1 Implement `DeformableMirror`-mirrored MLA-to-detector misregistration (`_rotationAngle`, `_grid_shift` in detector px, `_radialScaling`, `_tangentialScaling`, `_anamorphosisAngle`, `flip_lr`/`flip_tb`), `@property` wrappers, `ApplyMisreg`/`GetMisreg`, inverse `F.grid_sample` detector warp, frame-based discrete 90-degree/flip `RoughCalibration`, `train()`/`eval()` `set_frozen` handling, and `SaveCalibration`/`LoadCalibration`; verify analytical reference-centroid shifts, 5-degree spot displacement rotation, rough 90-degree/flip recovery, and checkpoint round-trips via `pytest tests/test_shack_hartmann_wfs.py -k "misreg or rough or save"`.
- [x] 3.2 Implement learnable local subaperture Zernike aberrations starting at Noll `j = 4` (`nSubapModes = 3` default, excluding piston/tip/tilt) with `per_subap_calibration` global-vs-independent tying; verify analytical 2D spot broadening without centroid bias under `100 nm` defocus and global-vs-per-lenslet gradient tying via `pytest tests/test_shack_hartmann_wfs.py -k "subap_aberration"`.
- [x] 3.3 Pair all learnable MLA-to-detector misregistration and subaperture aberration parameters with `float64`/`complex128` `torch.autograd.gradcheck` and masked-pupil `non-NaN` backward tests across both `forward` (frames) and `GetSlopes`, verifying `pytest tests/test_shack_hartmann_wfs.py -k "gradcheck"` passes.

## 4. Pipeline Integration and Full Suite Verification

- [x] 4.1 Update `AI4AO/FramePreprocess.py` to read `getattr(wfs, "extract_crop_base", self.Nres)` so `ShackHartmannWFS` outputs full spot-array `(B, 1, Nout, Nout)` preprocessed frames while keeping `PyramidWFS` and `ZernikeWFS` unchanged; verify closed-loop CNN training step gradients with `Trainer` and `GDReconstructor` compatibility via `pytest tests/test_frame_preprocess.py tests/test_shack_hartmann_wfs.py -k "preprocess or trainer or gd"`.
- [x] 4.2 Verify out-of-the-box `TwinCalibrator` digital-twin calibration (`fit_pupil_to_reference`, `rough_calibrate_dm`, `fit_dm_and_offsets`, `crosstalk_diagnostic`) on 2D reference frames and 3D `(Nmodes, Npix, Npix)` interaction matrices from a misregistered `ShackHartmannWFS` and `DeformableMirror` (with zero edits to `TwinCalibrator.py` or `DeformableMirror.py`) via `pytest tests/test_shack_hartmann_wfs.py -k "calibrator"`.
- [x] 4.3 Run the full test suite (`pytest tests/`) and `openspec validate "add-shack-hartmann-wfs" --strict` to confirm all unit, autograd, and end-to-end integration checks pass cleanly.

## Workflow follow-up

- Sync specs and archive `add-shack-hartmann-wfs` once `openspec validate` and `pytest` pass cleanly.
