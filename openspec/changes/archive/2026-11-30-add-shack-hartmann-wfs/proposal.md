# Proposal

## Why

AI4AO currently provides Fourier-filtering wavefront sensors (`PyramidWFS` and `ZernikeWFS`), leaving out the Shack-Hartmann wavefront sensor (SH-WFS) widely deployed on adaptive optics benches and telescopes. Adding an end-to-end differentiable PyTorch `ShackHartmannWFS` following AI4AO's pure frame-based sensor philosophy enables gradient-based digital-twin calibration directly on 2D detector frames and 3D pixel-map interaction matrices—jointly constraining microlens-array-to-detector misregistration and spot-shaping subaperture aberrations—while driving neural reconstructors in closed loop without modifying `TwinCalibrator` or `DeformableMirror`.

## What Changes

- Add `ShackHartmannWFS` (and alias `SHWFS`) in `AI4AO/ShackHartmannWFS.py`, subclassing `AI4AO.TorchPropagator.WFS` and re-exported in `AI4AO/__init__.py`.
- Follow `PyramidWFS`'s pure frame-based `WFS` contract:
  - `forward(opd, pupil)` / `Propagator(opd, pupil)` always return flux-normalized 2D detector spot-array frames `(B, Npix, Npix)` (with optional `PoissonNoise` and readout noise `RON`), so `wfs.reference_intensity` `(Npix, Npix)`, 3D pixel-map `wfs.iMat` `(Nmodes, Npix, Npix)`, `TwinCalibrator`, `DeformableMirror.RoughCalibration`, `GDReconstructor`, and `Physics_loss` work out-of-the-box.
  - Provide stateless differentiable slope/centroid helpers (`ExtractSlopes(frame)`, `GetSlopes(opd, pupil=None, subtract_reference=False)`, and `PackSlopes` / `UnpackSlopes` for 1D `(B, 2 * nValidSubap)` vectors) alongside `forward` (analogous to `WFS.GetPSF`) for diagnostics, analytical verification, and slope-based utilities.
- Support hybrid `WFSParams` configuration: canonical dimensionless keys (`nSubap`, `nPixPerSubap`, `sampling` in pixels per `lambda / d_sub` with `d_sub = D / nSubap`, optional `Npix` override) plus optional physical `f_lenslet` and `pixelSize` conversion, polychromatic sensing via `wfs.wavelength`, automatic differentiable bilinear pupil resampling when `Nres % nSubap != 0`, and optional inter-subaperture spot spillover (`spotCrosstalk=True`, default `False`).
- Model learnable MLA-to-detector geometric misregistration mirroring `DeformableMirror`'s reparameterized `nn.Parameter` / `@property` conventions (`rotationAngle` in deg, `shiftX`/`shiftY` in detector pixels, `radialScaling`/`tangentialScaling` in %, `anamorphosisAngle` in deg, `flip_lr`/`flip_tb`, `ApplyMisreg`/`GetMisreg`, and discrete 90-degree/flip `RoughCalibration` on 2D/3D frames).
- Model learnable subaperture-level optical aberrations from misalignments via local Zernike modes starting at Noll $j = 4$ (defocus and astigmatism by default, configurable `nSubapModes`, excluding piston/tip/tilt to prevent degeneracy with geometric shifts), tied globally across lenslets by default with optional `per_subap_calibration=True` (leaving full-pupil static NCPA to `TwinCalibrator.ref_opd`).
- Perform a single surgical, backward-compatible hook in `AI4AO/FramePreprocess.py` (`getattr(wfs, "extract_crop_base", self.Nres)`) so `FramePreprocess` crops the full `nSubap * nPixPerSubap + Extract_pupils_pad` spot array into `(B, 1, Nout, Nout)` for `Trainer` without changing `PyramidWFS` or `ZernikeWFS` behavior.
- Add comprehensive unit, analytical-optics, masked-pupil gradient safety, `float64`/`complex128` `torch.autograd.gradcheck`, and calibration/training integration tests under `tests/`.

## Capabilities

### New Capabilities
- `shack-hartmann-wfs`: Differentiable frame-based Shack-Hartmann wavefront sensor simulation, stateless differentiable slope extraction, MLA-to-detector misregistration and subaperture aberration calibration, and closed-loop pipeline integration.

### Modified Capabilities
<!-- No existing specs in openspec/specs/; existing public APIs remain backward-compatible. -->

## Impact

- **New module**: `AI4AO/ShackHartmannWFS.py` (`ShackHartmannWFS`, `SHWFS`).
- **Updated modules (backward-compatible)**:
  - `AI4AO/__init__.py` (export `ShackHartmannWFS`, `SHWFS`).
  - `AI4AO/FramePreprocess.py` (`extract_crop_base` fallback to `Nres` so SH-WFS crops the full spot array while `PyramidWFS` and `ZernikeWFS` stay untouched).
- **Untouched existing modules**: `AI4AO/TwinCalibrator.py`, `AI4AO/DeformableMirror.py`, `AI4AO/Trainer.py`, `AI4AO/GDReconstructor.py`, `AI4AO/LossFunctions.py` work directly with `ShackHartmannWFS`'s 2D/3D frame contract.
- **Tests**: `tests/conftest.py` (SH-WFS tiny fixtures), `tests/test_shack_hartmann_wfs.py`, and SH-WFS coverage in `tests/test_differentiability.py`.
- **Dependencies**: None added (uses existing `torch`, `numpy`, and `pytest`).
