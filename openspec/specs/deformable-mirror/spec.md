# deformable-mirror Specification

## Purpose

Defines the behavioral contract for deformable mirror modal-to-command (`M2C`) Zernike basis projection, including physical unit scaling, double-precision projection accuracy, resolution-independent singular-value regularization, dead-actuator zeroing, and warning-free execution across CPU, CUDA, and MPS devices.

## Requirements

### Requirement: Zernike modal-to-command projection accuracy and scaling
`DeformableMirror.MakeZernikeM2C(nModes=None, rcond=1e-5)` SHALL return a real 2-D tensor `M2C` of shape `(totalAct, nModes)` on the mirror's device and influence-function floating dtype, mapping dimensionless modal coefficients (where `1.0` equals `1 rad` RMS phase at the band-center sensing wavelength `lambda_c`, i.e., `lambda_c / (2 * pi)` meters OPD over the circular DM pupil) to least-squares actuator commands matching double-precision Moore-Penrose projection.

#### Scenario: Modal surface RMS and double-precision projection parity
- **GIVEN** a `DeformableMirror` on `cpu`, `cuda`, or `mps` with pupil grid `(Nres, Nres)` in pixels, influence functions in meters (`(totalAct, Nres, Nres)`), and band-center sensing wavelength `lambda_c` in meters
- **WHEN** `M2C = dm.MakeZernikeM2C(nModes)` is computed with default `rcond=1e-5`
- **THEN** `M2C` has shape `(totalAct, nModes)`, resides on `dm.IF.device` with `dtype == dm.IF.dtype`, matches the exact `float64` Moore-Penrose projection `(Z_m @ pinv(IF[:, pupil], rcond=1e-5)).T` within `atol=1e-5` in dimensionless command units, and a unit poke on low-order Zernike modes produces an in-pupil OPD standard deviation within `5%` of `lambda_c / (2 * pi)` meters

### Requirement: Resolution-independent singular-value cutoff and dead-actuator zeroing
`DeformableMirror.MakeZernikeM2C` SHALL apply the relative singular-value cutoff `rcond` independently of the pupil pixel count `N_pupil`, retaining all actuator modes with `sigma_i / sigma_max > rcond`, assigning zero command amplitude to actuators with zero in-pupil influence response, and raising `ValueError` if `rcond < 0` or non-finite.

#### Scenario: High-resolution pupil grid retains active DM modes without MPS fallback warning
- **GIVEN** a `DeformableMirror` whose influence matrix `IF[:, pupil]` exceeds `32,768` bytes and has minimum physical singular-value ratio `sigma_min / sigma_max > 1e-4` (even when `eps_float32 * N_pupil > sigma_min / sigma_max`)
- **WHEN** `M2C = dm.MakeZernikeM2C(nModes, rcond=1e-5)` is called on `cpu`, `cuda`, or `mps` under `warnings.catch_warnings(record=True)`
- **THEN** no `linalg.svd` threadgroup-memory fallback `UserWarning` is emitted and all active singular modes above `rcond` are retained so `M2C` agrees with `float64` Moore-Penrose projection within `atol=1e-5`

#### Scenario: Dead or unilluminated actuators receive zero modal command
- **GIVEN** a `DeformableMirror` with `per_actuator_calibration=True` where one or more actuators have zero stroke (`sign[k] == 0.0` m) or zero in-pupil support
- **WHEN** `M2C = dm.MakeZernikeM2C(nModes)` is computed
- **THEN** `M2C` contains only finite values and every zero-response actuator row `M2C[k, :]` has maximum absolute command `<= 1e-6`

#### Scenario: Invalid rcond parameter raises ValueError
- **GIVEN** any `DeformableMirror` instance
- **WHEN** `dm.MakeZernikeM2C(rcond=-1e-3)` or `dm.MakeZernikeM2C(rcond=float("nan"))` is called
- **THEN** a `ValueError` is raised
