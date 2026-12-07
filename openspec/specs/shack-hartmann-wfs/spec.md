# shack-hartmann-wfs Specification

## Purpose

Provides an end-to-end differentiable, frame-based Shack-Hartmann wavefront sensor (`ShackHartmannWFS`) with stateless differentiable slope helpers, learnable MLA-to-detector geometric misregistration and local lenslet aberrations, and out-of-the-box compatibility with AI4AO's calibration and closed-loop training pipelines.

## Requirements

### Requirement: Subaperture Grid and Scale Configuration
The sensor SHALL accept input OPD tensors `(B, Nres, Nres)` in meters (`m`), telescope diameter `D` in `m`, sensing wavelength in `m`, `nSubap`, `nPixPerSubap`, and focal `sampling` in pixels per `lambda / d_sub` (`d_sub = D / nSubap`, or derived from `f_lenslet` in `m` and `pixelSize` in `m`). When `Nres % nSubap != 0`, `(opd, pupil)` SHALL be differentiably resampled onto `nSubap * ceil(Nres / nSubap)`.

#### Scenario: Physical focal length and pixel size match dimensionless sampling
- **GIVEN** `D = 1.0 m`, `nSubap = 10` (`d_sub = 0.1 m`), `Wavelength = 500e-9 m`, `f_lenslet = 20.0 m`, and `pixelSize = 50e-6 m` (implying `sampling = 2.0 px / (lambda / d_sub)`)
- **WHEN** an input `opd` `(2, 40, 40)` in `m` is propagated and compared against an otherwise identical sensor configured with `sampling = 2.0`
- **THEN** both detector frames and `ExtractSlopes` centroids match within `atol = 1e-6`

#### Scenario: Non-divisible pupil resolution resamples differentiably
- **GIVEN** `Nres = 36`, `nSubap = 10`, and `nPixPerSubap = 6`
- **WHEN** an `opd` tensor `(2, 36, 36)` in `m` (`50e-9 m` RMS) with `requires_grad=True` is propagated
- **THEN** the detector frame has shape `(2, 60, 60)` and backpropagating spatial variance yields finite, non-zero `opd.grad` of shape `(2, 36, 36)`

### Requirement: Detector Frame Forward Model and Stateless Slope Helpers
`forward` and `Propagator` SHALL always return flux-normalized 2D detector frames `(B, Npix, Npix)` summing to `1.0` per sample (`reference_intensity` of shape `(Npix, Npix)`). Stateless helpers `ExtractSlopes(frame)` and `GetSlopes(opd, pupil=None, subtract_reference=False)` SHALL return centroids `(B, 2, nSubap, nSubap)` in detector pixels (`channel 0` column `x`, `channel 1` row `y`), with `PackSlopes`/`UnpackSlopes` for `(B, 2 * nValidSubap)`.

#### Scenario: Forward pass returns normalized 2D spot-array frame
- **GIVEN** `nSubap = 6`, `nPixPerSubap = 8` (`Npix = 48`), and `useNoise = False`
- **WHEN** an `opd` `(3, 24, 24)` in `m` is passed to `wfs(opd)`
- **THEN** the output tensor has shape `(3, 48, 48)`, non-negative entries, and per-sample sum within `atol = 1e-5` of `1.0`

#### Scenario: Flat wavefront yields symmetric spots and zero raw centroids
- **GIVEN** nominal zero misregistration, zero subaperture aberrations, and a flat `0.0 m` wavefront for both even (`8`) and odd (`9`) `nPixPerSubap`
- **WHEN** `GetSlopes(opd)` is evaluated with `useNoise = False`
- **THEN** raw centroids across all subapertures equal `0.0 px` within `atol = 1e-5`

#### Scenario: Pure wavefront tilt produces analytical spot shift
- **GIVEN** `D = 1.0 m`, `nSubap = 4` (`d_sub = 0.25 m`), `Wavelength = 500e-9 m`, `sampling = 2.0 px / (lambda / d_sub)`, `nPixPerSubap = 12`, and a linear column-axis tilt OPD with peak-to-valley `4.0 * 500e-9 m` across `D` (`1.0 lambda / d_sub`, or `0.41253 arcsec`)
- **WHEN** `ExtractSlopes` is evaluated on the propagated frame over fully illuminated interior subapertures
- **THEN** column centroids `sx` equal `2.0 px` within `rtol = 0.05` and row centroids `sy` equal `0.0 px` within `atol = 1e-4`

#### Scenario: Valid-subaperture 1D vector pack and unpack round-trip
- **GIVEN** `nValidSubap` illuminated subapertures selected by `lightThreshold` (or an explicit `(nSubap, nSubap)` boolean mask)
- **WHEN** a slope map `(B, 2, nSubap, nSubap)` is packed into `(B, 2 * nValidSubap)` and unpacked back to `(B, 2, nSubap, nSubap)`
- **THEN** valid subaperture entries match the input within `atol = 0.0` and invalid subapertures equal `0.0`

### Requirement: Polychromatic and Crosstalk Spot Propagation
When `wavelength` is a 1-D tensor of `Nwavelength` values in `m`, the sensor SHALL propagate all wavelengths in parallel with achromatic OPD-tilt spot shifts and diffraction widths scaling as `lambda / lambda_c`. With `spotCrosstalk=False` (default), spots SHALL remain isolated per MLA tile; with `spotCrosstalk=True`, spots SHALL overlap across a `2x` subaperture field of view before detector warping.

#### Scenario: Polychromatic tilt remains achromatic while spot width scales with wavelength
- **GIVEN** `wavelength = [500e-9, 750e-9] m` and a pure linear tilt `opd` in `m`
- **WHEN** propagated with `collapse_wvl=False` and `collapse_wvl=True`
- **THEN** per-wavelength frames have shape `(B, 2, Npix, Npix)`, spot centroids extracted per channel agree between `500 nm` and `750 nm` within `atol = 0.05 px`, and the collapsed frame sums to `1.0` within `atol = 1e-5`

#### Scenario: Large tilt spills into adjacent subaperture when crosstalk enabled
- **GIVEN** a large wavefront tilt shifting a subaperture spot by `0.65 * nPixPerSubap` pixels toward its neighbor
- **WHEN** propagated with `spotCrosstalk=True` versus `spotCrosstalk=False`
- **THEN** flux in the neighboring detector subaperture increases under `spotCrosstalk=True` without periodic wrap-around onto the opposite edge of the source subaperture

### Requirement: Learnable MLA-to-Detector Geometric Misregistration
The sensor SHALL parameterize MLA-to-detector misalignment with learnable parameters: `rotationAngle` (`deg`), `shiftX` and `shiftY` (`detector px` along column `x` and row `y`), `radialScaling` and `tangentialScaling` (`%`), `anamorphosisAngle` (`deg`), plus discrete `flip_lr` and `flip_tb` booleans, exposed through unit-scaled parameters, `ApplyMisreg` / `GetMisreg`, and discrete `RoughCalibration`.

#### Scenario: MLA-to-detector shift offsets flat-wavefront spots on the detector
- **GIVEN** `shiftX = 1.25 px` and `shiftY = -0.75 px` on a flat `0.0 m` wavefront with `nPixPerSubap = 10`
- **WHEN** `BuildReferenceIntensity()` runs and `ExtractSlopes(reference_intensity[None])` is evaluated
- **THEN** interior valid reference centroids equal `(+1.25, -0.75) px` within `atol = 0.05 px`

#### Scenario: Small MLA rotation couples orthogonal spot displacements
- **GIVEN** `rotationAngle = 5.0 deg` and a pure x-tilt OPD input
- **WHEN** differential centroids `(sx, sy)` are extracted from pushed vs. reference frames
- **THEN** the measured displacement angle `atan2(sy, sx)` on interior valid subapertures equals `5.0 deg` within `atol = 0.3 deg`

#### Scenario: Discrete rough calibration recovers 90-degree camera mounting and flips
- **GIVEN** a target 2D `reference_intensity` or 3D `(Nmodes, Npix, Npix)` interaction matrix from a synthetic bench sensor with `rotationAngle = 90.0 deg` and `flip_lr = True`
- **WHEN** `RoughCalibration` runs on `ShackHartmannWFS`
- **THEN** the calibrated sensor recovers `rotationAngle = 90.0 deg` and `flip_lr = True`

### Requirement: Learnable Subaperture Optical Misalignment Aberrations
The sensor SHALL model local optical misalignment aberrations across each lenslet via learnable Zernike modes starting at Noll `j = 4` (defocus and astigmatism by default, configurable `nSubapModes`, excluding piston/tip/tilt) in `m` of OPD. Modes SHALL be tied globally across lenslets when `per_subap_calibration=False` and independent per lenslet when `per_subap_calibration=True`.

#### Scenario: Subaperture defocus broadens 2D spots without shifting centroids
- **GIVEN** `100e-9 m` (`100 nm`) RMS subaperture defocus (`j = 4`) on a flat `0.0 m` wavefront
- **WHEN** propagated with `useNoise = False`
- **THEN** peak detector spot intensity is strictly lower than at `0.0 m` defocus while `ExtractSlopes` raw centroids remain `0.0 px` within `atol = 1e-5`

#### Scenario: Global versus per-subaperture calibration gradient tying
- **GIVEN** a non-uniformly weighted loss over detector subaperture regions
- **WHEN** backpropagated to the raw subaperture aberration parameter
- **THEN** per-lenslet gradients are equal across all lenslets when `per_subap_calibration=False` (`atol = 1e-6`) and distinct across lenslets when `per_subap_calibration=True`

### Requirement: Smooth Differentiable Centroiding and Autograd Invariants
`ExtractSlopes` SHALL compute smooth Center-of-Gravity with optional `softplus` thresholding and Gaussian windowing, guarding zero-flux denominators so unilluminated or masked subapertures output `0.0 px` with finite (`non-NaN`) gradients. Both `forward` and `ExtractSlopes`/`GetSlopes` SHALL preserve `float64` / `complex128` precision and pass `torch.autograd.gradcheck`.

#### Scenario: Partially illuminated and fully occluded pupils yield finite gradients
- **GIVEN** an annular aperture (`centralObstruction = 0.3`) multiplied by a half-plane mask zeroing half the pupil
- **WHEN** scalar losses on both `wfs(opd, pupil)` frames and `wfs.GetSlopes(opd, pupil)` are backpropagated to `opd`, MLA-to-detector misregistration parameters, and subaperture aberration parameters
- **THEN** occluded subapertures output `0.0 px` in `GetSlopes` and every gradient tensor satisfies `torch.isfinite(grad).all()`

#### Scenario: Double-precision autograd gradcheck passes
- **GIVEN** a `ShackHartmannWFS` cast to `float64` (`complex128` optical field) with `useNoise = False`, non-zero `opd` (`50e-9 m` RMS), non-zero misregistration, and non-zero subaperture aberrations
- **WHEN** `torch.autograd.gradcheck` evaluates both `forward` (2D frame) and `GetSlopes` (including `softplus` thresholding)
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

### Requirement: Pipeline Compatibility with FramePreprocess, TwinCalibrator, and Trainer
`FramePreprocess` SHALL extract the full spot array `(B, 1, Nout, Nout)` (`Ncrop = nSubap * nPixPerSubap + Extract_pupils_pad`, binned by `Bin_factor`) for `Trainer` without altering `PyramidWFS` or `ZernikeWFS`. `BuildInteractionMatrix`, `BuildReconstructionMatrix`, `DeformableMirror.RoughCalibration`, and `TwinCalibrator` SHALL operate directly on `(Npix, Npix)` reference frames and 3D `(Nmodes, Npix, Npix)` interaction matrices.

#### Scenario: Closed-loop reconstructor training on 2D SH frames
- **GIVEN** `ShackHartmannWFS` paired with `FramePreprocess`, `DeformableMirror`, `PhaseDataset`, and `Trainer`
- **WHEN** a 1-channel CNN reconstructor executes a closed-loop training step
- **THEN** preprocessed frames have shape `(B, 1, Nout, Nout)` and reconstructor weights receive finite, non-zero gradients

#### Scenario: Digital-twin bench calibration on 2D reference and 3D frame interaction matrices
- **GIVEN** a synthetic bench `(Npix, Npix)` `reference_intensity` and 3D `(Nmodes, Npix, Npix)` `iMat` generated with known MLA-to-detector rotation/shift, subaperture defocus, and DM misregistration
- **WHEN** `TwinCalibrator` runs `fit_pupil_to_reference`, `rough_calibrate_dm`, and `fit_dm_and_offsets` with `live_plot=False`
- **THEN** the fitting losses decrease and `crosstalk_diagnostic` returns a finite `(Nmodes, Nmodes)` matrix without modifying `TwinCalibrator` or `DeformableMirror`
