# wfs-backbone Specification

## Purpose

Defines shared optical backbone invariants for pupil amplitude composition, subclass unbinned frame sizing and detector binning, smooth low-SNR noisy frame normalization, and headless calibration imports across wavefront sensors and cameras.

## Requirements

### Requirement: Single-Application Instrument Pupil and Multiplicative External Pupil
When `pupil=None` in forward propagation or interaction-matrix construction, a sensor or focal-plane camera SHALL apply its registered 2D `(Nres, Nres)` amplitude map once. When an external `pupil` tensor is provided, the optical field amplitude SHALL equal the elementwise product of the registered instrument pupil and `pupil`.

#### Scenario: Smooth spidered pupil is applied once when pupil argument is omitted
- **GIVEN** a sensor and a focal-plane camera of resolution `Nres = 16`, diameter `D = 8.0 m`, and wavelength `700e-9 m` configured with a continuous spidered pupil `A` containing fractional edge/spider transmittances `0 < A < 1`
- **WHEN** `wfs(opd)` (`pupil=None`) and `BuildInteractionMatrix(modes)` (`pupil=None`) are compared against passing an all-ones external `pupil` `(16, 16)`, and `camera(zeros)` total integrated entrance flux is evaluated on a full-FoV grid
- **THEN** `pupil=None` frames and interaction matrices match the all-ones external `pupil` results within `atol = 1e-6`, and the focal-plane entrance flux equals `sum(A^2) / sum(A)` rather than `sum(A^4) / sum(A)` within `rtol = 1e-4`

#### Scenario: External amplitude offset multiplies instrument pupil differentiably
- **GIVEN** a `float64` sensor with spidered instrument pupil `A` `(8, 8)` and an external positive amplitude modulation `ext_pupil = exp(log_amp)` initialized to `1.0` with `log_amp.requires_grad = True`
- **WHEN** `torch.autograd.gradcheck` evaluates sensor propagation with respect to `(opd, log_amp)`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

### Requirement: Subclass Frame Size and Detector Binning Validation
Sensor initialization SHALL resolve the unbinned square detector grid dimension `Npix` prior to validating `detectorBinning` (a positive integer dividing `Npix`), set `Ndet = Npix // detectorBinning`, sum `detectorBinning x detectorBinning` intensity blocks linearly into `(B, Ndet, Ndet)` prior to noise addition, and scale detector center coordinates by `1 / detectorBinning`.

#### Scenario: Non-divisible pupil resolution with divisible detector frame bins cleanly
- **GIVEN** a sensor with pupil resolution `Nres = 25`, unbinned detector frame `Npix = 24`, `detectorBinning = 2` (`Ndet = 12`), and `useNoise = False`
- **WHEN** an `opd` `(2, 25, 25)` in `m` with `requires_grad=True` is propagated
- **THEN** the output frame has shape `(2, 12, 12)`, equals the `2 x 2` block sum of the `detectorBinning = 1` frame within `atol = 1e-6`, and produces finite non-zero `opd.grad`

#### Scenario: Non-divisor detectorBinning raises ValueError
- **GIVEN** a sensor configuration whose unbinned frame size is `Npix = 24` and `detectorBinning = 5`
- **WHEN** the sensor is instantiated
- **THEN** initialization raises `ValueError`

### Requirement: Smooth Low-SNR Positive Denominator Floor in Noisy Frame Normalization
For unit-sum normalized sensors (`normalize_frame = True`) with `useNoise = True`, noisy frame normalization SHALL divide the noisy photoelectron and readout-noise frame by a $C^\infty$ smooth, strictly positive `softplus`-floored denominator of the frame sum that equals the exact measured sum at high SNR and prevents zero-crossings or global sign inversions when readout noise dominates.

#### Scenario: High-SNR noisy frames preserve exact unit sum
- **GIVEN** a unit-sum normalized sensor with `useNoise = True`, `Nphotons = 1e4`, and `RON = 0.0`
- **WHEN** an `opd` batch `(2, Nres, Nres)` in `m` is propagated
- **THEN** each noisy output frame sums to `1.0` within `rtol = 1e-5`

#### Scenario: Extreme RON-dominated low-flux frames avoid sign inversion and NaN gradients
- **GIVEN** a unit-sum normalized sensor with `useNoise = True`, low flux `Nphotons = 2.0`, and high readout noise `RON = 10.0` across `(32, 32)` detector pixels
- **WHEN** `64` noisy frames are drawn for an `opd` tensor with `requires_grad=True` and backpropagated through a quadratic frame loss
- **THEN** every normalization denominator is strictly positive, all output frames and `opd.grad` values are finite (`non-NaN`, `non-Inf`), and positive bright-spot expectations are never inverted by negative total-flux sums

### Requirement: Headless Package Import Without Optional Notebook Display Dependencies
Importing the package and executing digital-twin calibration routines with `live_plot = False` SHALL succeed in headless Python environments without optional interactive notebook display packages installed.

#### Scenario: Calibration runs with live_plot disabled when notebook display module is absent
- **GIVEN** a Python process in which `IPython` and `IPython.display` are unavailable in `sys.modules`
- **WHEN** the package and calibration module are imported and a reference-frame fit runs for `2` iterations with `live_plot = False`
- **THEN** import and optimization complete without `ModuleNotFoundError` and return a finite scalar loss
