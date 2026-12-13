# shack-hartmann-wfs Specification

## Purpose

Provides an end-to-end differentiable, frame-based Shack-Hartmann wavefront sensor (`ShackHartmannWFS`) with stateless differentiable slope helpers, learnable MLA-to-detector geometric misregistration and local lenslet aberrations, and out-of-the-box compatibility with AI4AO's calibration and closed-loop training pipelines.

## Requirements

### Requirement: Subaperture Grid and Scale Configuration
The sensor SHALL accept OPD `(B, Nres, Nres)` in `m`, `D` in `m`, wavelength in `m`, `nSubap`, `nPixPerSubap`, optional `detectorBinning` dividing `Npix` (`Ndet = Npix // detectorBinning`), and one scale: `sampling` (`px` per `lambda_c / d_sub`), `subapFoV` (`lambda_c / d_sub`), `pixelScale` (`arcsec/px`), `subapFoV_arcsec` (`arcsec`), or `f_lenslet` and `pixelSize` (`m`). Scale setters SHALL refresh references, and non-divisible `Nres` SHALL resample differentiably.

#### Scenario: Physical focal length and pixel size match dimensionless sampling
- **GIVEN** `D = 1.0 m`, `nSubap = 10` (`d_sub = 0.1 m`), `Wavelength = 500e-9 m`, `f_lenslet = 20.0 m`, and `pixelSize = 50e-6 m` (implying `sampling = 2.0 px / (lambda / d_sub)`)
- **WHEN** an input `opd` `(2, 40, 40)` in `m` is propagated and compared against an otherwise identical sensor configured with `sampling = 2.0`
- **THEN** both detector frames and `ExtractSlopes` centroids match within `atol = 1e-6`

#### Scenario: Dimensionless and arcsecond FoV configurations and runtime setters agree
- **GIVEN** `D = 8.0 m`, `nSubap = 16` (`d_sub = 0.5 m`), `Wavelength = 700e-9 m`, `nPixPerSubap = 8`, and four sensors configured equivalently via `sampling = 2.0`, `subapFoV = 4.0`, `pixelScale` (`0.5 * (700e-9 / 0.5) * 206264.806247 arcsec/px`), and `subapFoV_arcsec` (`8 * pixelScale arcsec`)
- **WHEN** `wfs(opd)` is evaluated across all four sensors and one sensor's angular FoV is doubled at runtime via `SetSubapFoV(8.0)` (`sampling = 1.0`)
- **THEN** all four initial frames match within `atol = 1e-6`, `reference_intensity` updates to unit sum (`atol = 1e-5`), and linear-tilt centroid shifts halve proportionally at `subapFoV = 8.0` within `rtol = 0.05`

#### Scenario: Non-divisible pupil resolution resamples differentiably
- **GIVEN** `Nres = 36`, `nSubap = 10`, and `nPixPerSubap = 6`
- **WHEN** an `opd` tensor `(2, 36, 36)` in `m` (`50e-9 m` RMS) with `requires_grad=True` is propagated
- **THEN** the detector frame has shape `(2, 60, 60)` and backpropagating spatial variance yields finite, non-zero `opd.grad` of shape `(2, 36, 36)`

### Requirement: Detector Frame Forward Model and Stateless Slope Helpers
`forward` and `Propagator` SHALL return unit-sum 2D frames `(B, Ndet, Ndet)`, applying `self.pupil` once when `pupil=None` and propagating registered `Companion` sources with per-source OPD tilts and contrasts. `ExtractSlopes` and `GetSlopes` SHALL return centroids `(B, 2, nSubap, nSubap)` in detector pixels (`channel 0` col `x`, `channel 1` row `y`) when `nPixPerSubap % detectorBinning == 0` (raising `ValueError` otherwise), with `PackSlopes` and `UnpackSlopes` for `(B, 2 * nValidSubap)`.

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

#### Scenario: Detector binning sums pixels linearly and validates subaperture slope extraction
- **GIVEN** two sensors with `Nres = 16`, `nSubap = 4`, `useNoise = False`, and `detectorBinning = 2`: one with `nPixPerSubap = 8` (`Npix = 32`, `Ndet = 16`) and one with `nPixPerSubap = 7` (`Npix = 28`, `Ndet = 14`)
- **WHEN** an `opd` `(2, 16, 16)` in `m` is propagated on both sensors and `ExtractSlopes` is called on each binned output frame
- **THEN** both output frames match the `2 x 2` block sum of their `detectorBinning = 1` counterparts within `atol = 1e-6`, `ExtractSlopes` returns `(2, 2, 4, 4)` centroids in binned detector pixels on the `nPixPerSubap = 8` sensor, and `ExtractSlopes` raises `ValueError` on the `nPixPerSubap = 7` sensor

#### Scenario: Off-axis companion shifts subaperture intensity and propagates companion gradients
- **GIVEN** a `ShackHartmannWFS` (`Nres = 16`, `D = 1.0 m`, `nSubap = 4`, `nPixPerSubap = 8`, `sampling = 2.0`, `Wavelength = 500e-9 m`, `useNoise = False`) with an added `Companion` whose `separation` (`arcsec`), `angle` (`deg`), and `contrast` are differentiable `torch.Tensor`s (`requires_grad=True`)
- **WHEN** `wfs(opd)` and `BuildInteractionMatrix(modes, companions=False)` versus `BuildInteractionMatrix(modes, companions=True)` are evaluated and a weighted detector loss is backpropagated
- **THEN** `companions=False` matches a companion-free calibration identically, `companions=True` alters both `reference_intensity` and `iMat`, and `opd.grad`, `separation.grad`, `angle.grad`, and `contrast.grad` are all finite and non-zero

### Requirement: Polychromatic and Crosstalk Spot Propagation
When `wavelength` is a 1-D tensor of `Nwavelength` values in `m`, the sensor SHALL propagate all wavelengths in parallel with achromatic OPD-tilt shifts, diffraction widths scaling as `lambda / lambda_c`, and optional non-negative `wavelengthWeights` (defaulting to equal weights). With `spotCrosstalk=False` (default), spots SHALL remain isolated per MLA tile; with `spotCrosstalk=True`, spots SHALL overlap across a `2x` subaperture field of view before detector warping.

#### Scenario: Polychromatic tilt remains achromatic while spot width scales with wavelength
- **GIVEN** `wavelength = [500e-9, 750e-9] m` and a pure linear tilt `opd` in `m`
- **WHEN** propagated with `collapse_wvl=False` and `collapse_wvl=True`
- **THEN** per-wavelength frames have shape `(B, 2, Ndet, Ndet)`, spot centroids extracted per channel agree between `500 nm` and `750 nm` within `atol = 0.05 px`, and the collapsed frame sums to `1.0` within `atol = 1e-5`

#### Scenario: Weighted polychromatic band matches explicit weighted combination of channels
- **GIVEN** `wavelength = [550e-9, 700e-9, 850e-9] m`, `wavelengthWeights = [0.2, 0.5, 0.3]`, `useNoise = False`, and a non-zero aberrated `opd`
- **WHEN** `wfs(opd)` (`collapse_wvl=True`) is compared against the flux-normalized weighted sum of the unnormalized per-wavelength spot intensities
- **THEN** the two detector frames match within `atol = 1e-6`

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
`FramePreprocess` SHALL extract the spot array `(B, 1, Nout, Nout)` using binned base extent `N_mla / detectorBinning + Extract_pupils_pad` for `Trainer` without altering `PyramidWFS` or `ZernikeWFS`. `BuildInteractionMatrix`, `BuildReconstructionMatrix`, `DeformableMirror.RoughCalibration`, `TwinCalibrator`, and `CalibrationConfig`-backed `SaveCalibration`/`LoadCalibration` SHALL operate directly on `(Ndet, Ndet)` reference frames and 3D `(Nmodes, Ndet, Ndet)` interaction matrices.

#### Scenario: Closed-loop reconstructor training on 2D SH frames
- **GIVEN** `ShackHartmannWFS` (including `detectorBinning >= 1`) paired with `FramePreprocess`, `DeformableMirror`, `PhaseDataset`, and `Trainer`
- **WHEN** a 1-channel CNN reconstructor executes a closed-loop training step
- **THEN** preprocessed frames have shape `(B, 1, Nout, Nout)` matching `N_mla // detectorBinning` plus padding, and reconstructor weights receive finite, non-zero gradients

#### Scenario: Digital-twin bench calibration on 2D reference and 3D frame interaction matrices
- **GIVEN** a synthetic bench `(Ndet, Ndet)` `reference_intensity` and 3D `(Nmodes, Ndet, Ndet)` `iMat` generated with known MLA-to-detector rotation/shift, subaperture defocus, and DM misregistration
- **WHEN** `TwinCalibrator` runs `fit_pupil_to_reference`, `rough_calibrate_dm`, and `fit_dm_and_offsets` with `live_plot=False`
- **THEN** the fitting losses decrease and `crosstalk_diagnostic` returns a finite `(Nmodes, Nmodes)` matrix without modifying `DeformableMirror`

### Requirement: Exact Dirichlet Matrix Fourier Transform and Automatic Subaperture Chunking
The sensor SHALL propagate subapertures via an achromatic `(n_eff, 2 * n_eff)` Matrix Fourier Transform and analytical real Dirichlet pixel integration in `float32`/`complex64` or `float64`/`complex128` with a straight-through zero floor (`frame >= 0` forward, exact linear Jacobian backward), auto-upsampling subapertures when tile FoV exceeds `n_sub_px * (lambda / d_sub)` and chunking subaperture tiles within workspace memory bounds.

#### Scenario: Exact band-limited pixel integration matches analytical Fourier integral to machine precision
- **GIVEN** a `float64` `ShackHartmannWFS` (`Nres = 16`, `nSubap = 2`, `nPixPerSubap = 7`, `D = 8.0 m`, `Wavelength = 700e-9 m`, `useNoise = False`) tested at both Nyquist-scale (`sampling = 1.023`) and wide-FoV (`sampling = 0.35`) with random `50e-9 m` RMS `opd`
- **WHEN** `wfs(opd)` is compared against an exact continuous trigonometric-polynomial integral of each subaperture's band-limited PSF over the detector pixel boundaries
- **THEN** the normalized 2D detector frames agree within `atol = 1e-12` in `float64` (`atol = 1e-6` in `float32`) with all entries `>= 0.0`

#### Scenario: Wide subaperture FoV beyond coarse pupil Nyquist shifts spots cleanly without grating lobes
- **GIVEN** a coarse pupil grid `Nres = 16`, `nSubap = 4` (`n_sub_px = 4`), `nPixPerSubap = 12`, wide `subapFoV = 12.0` (`sampling = 1.0 px / (lambda / d_sub)`), and a pure linear +x tilt of `+3.5 lambda / d_sub` (`+3.5 px`, exceeding the raw `+-2 lambda / d_sub` coarse Nyquist limit)
- **WHEN** `wfs(opd)` and `ExtractSlopes` are evaluated
- **THEN** interior valid subaperture column centroids equal `+3.5 px` within `atol = 0.15 px` with no phantom grating-lobe peak on the negative-x side

#### Scenario: Subaperture chunking matches unchunked propagation and preserves autograd
- **GIVEN** a `ShackHartmannWFS` evaluated on an `opd` batch with `requires_grad=True` under a forced small workspace chunk budget (splitting subapertures across multiple chunks) versus an unbounded single-chunk budget
- **WHEN** forward detector frames and backpropagated `opd.grad` tensors are compared
- **THEN** chunked and unchunked detector frames and gradients match within `atol = 1e-6`

#### Scenario: Double-precision gradcheck passes across OPD, wavelength, spectral weights, and subaperture FoV
- **GIVEN** a `float64` `ShackHartmannWFS` (`Nres = 8`, `nSubap = 2`, `nPixPerSubap = 4`, `useNoise = False`) with `opd`, polychromatic `wavelength = [550e-9, 750e-9] m`, `wavelengthWeights = [0.35, 0.65]`, and `subapFoV` all carrying `requires_grad=True`
- **WHEN** `torch.autograd.gradcheck` evaluates both `wfs(opd)` and `wfs.GetSlopes(opd)` as functions of `(opd, wavelength, wavelengthWeights, subapFoV)`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

### Requirement: Mask-Edge Linear OPD Extrapolation Before Subaperture Upsampling
Prior to non-divisible grid resampling or per-subaperture `L_opd` upsampling, the sensor SHALL linearly extrapolate `opd` by 1 pixel into 8-connected exterior pixels where optical amplitude is strictly zero (`amp == 0`) using `2 * P1 - P2` along valid interior pairs (falling back to `P1`), preserving exact linearity in `opd` and leaving positive smooth apodizations (`amp > 0`) unaltered.

#### Scenario: Binary circular pupil eliminates boundary tilt cliff during subaperture upsampling
- **GIVEN** a `ShackHartmannWFS` (`Nres = 64`, `nSubap = 8`, `nPixPerSubap = 8`, `sampling = 1.0`, `spotCrosstalk = True`, `useNoise = False`) with a binary `{0.0, 1.0}` circular pupil and a linear tilt `opd` zeroed outside the binary pupil (`opd * binary_pupil`)
- **WHEN** `GetSlopes(opd * binary_pupil, subtract_reference=True)` on partially illuminated valid rim subapertures is compared against `GetSlopes(opd_unmasked, subtract_reference=True)`
- **THEN** valid subaperture centroids agree within `atol = 0.015 px` across the entire aperture

#### Scenario: Extrapolated upsampling passes float64 gradcheck on partially occluded binary masks
- **GIVEN** a `float64` `ShackHartmannWFS` (`Nres = 8`, `nSubap = 2`, `nPixPerSubap = 6`, `sampling = 0.8`, `spotCrosstalk = True`, `useNoise = False`) with a binary half-annular pupil containing `amp == 0` exterior pixels and `opd` with `requires_grad=True`
- **WHEN** `torch.autograd.gradcheck` evaluates `wfs(opd)` and `wfs.GetSlopes(opd)`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

### Requirement: Runtime Telescope Pupil Attachment and Subaperture Refresh
`SetPupil(pupil, update_valid_subaps=True)` SHALL validate and register a 2D `(Nres, Nres)` non-negative real pupil amplitude map, refresh `pupil_logical` and `reference_intensity` (applying `self.pupil` once when `pupil=None`), and—when `update_valid_subaps=True` without an explicit `validSubaps` override—recompute `valid_subaps` from `lightThreshold` while preserving `float64` `gradcheck`.

#### Scenario: Attaching a spidered pupil refreshes valid subapertures and reference spots without squaring amplitude
- **GIVEN** a `ShackHartmannWFS` initialized with `centralObstruction = 0.0` (`Nres = 32`, `nSubap = 8`, `lightThreshold = 0.5`, `useNoise = False`)
- **WHEN** `SetPupil` is called with a `(32, 32)` smooth spidered annular pupil `A` (`0 <= A <= 1`)
- **THEN** `nValidSubap` excludes obstructed subapertures, `reference_intensity` equals `wfs(zeros)` with single-power amplitude `A` (matching a sensor with `self.pupil = ones` evaluated at `pupil = A` within `atol = 1e-6`), and occluded subapertures output `0.0 px` in `ExtractSlopes(reference_intensity)`

#### Scenario: Double-precision gradcheck passes from geometric spider parameters through SH-WFS frames and slopes
- **GIVEN** a `float64` `ShackHartmannWFS` (`Nres = 8`, `nSubap = 2`, `nPixPerSubap = 4`, `spotCrosstalk = True`, `useNoise = False`) and a `float64` smooth spidered pupil parameterized by differentiable `spider_width` and `spider_angle` tensors (`requires_grad=True`)
- **WHEN** `torch.autograd.gradcheck` evaluates `wfs(opd, pupil=pupil_fn(w, ang))` and `wfs.GetSlopes(opd, pupil=pupil_fn(w, ang))`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`
