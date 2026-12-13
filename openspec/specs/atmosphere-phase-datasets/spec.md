# atmosphere-phase-datasets Specification

## Purpose

Specifies pupil-support masking, apodization-weighted piston removal, and batch amplitude mask contracts for multilayer atmospheric phase-screen datasets (`InfinitePhaseScreen` and `PhaseDataset`).

## Requirements

### Requirement: Binary-Support Atmospheric OPD Masking and Apodization-Weighted Piston Removal
Multilayer atmosphere compression and piston removal SHALL mask output OPD maps `(B, Nres, Nres)` in `m` strictly by binary aperture support `(pupil > 0)` without scaling active OPD values by fractional transmittances `0 < pupil < 1`, while subtracting the `pupil`-weighted spatial mean piston across active support pixels.

#### Scenario: Continuous spidered pupil preserves uncorrupted tilt OPD and exact zero weighted piston
- **GIVEN** an atmospheric dataset of grid `Nres = 32` and diameter `D = 8.0 m` assigned a continuous spidered pupil `A` containing fractional boundary pixels `0 < A < 1`, and a single atmospheric layer equal to a pure linear x-tilt OPD `T` in `m`
- **WHEN** `CompressAtmosphere()` produces `opd` `(B, 32, 32)` in `m`
- **THEN** on every pixel with `A > 0`, `opd` equals `T - mean_A(T)` within `atol = 1e-7 * max(|T|)` (unscaled by `A`), the `A`-weighted mean `(opd * A).sum(dim=(-2, -1)) / A.sum()` equals `0.0 m` within `atol = 1e-6 * max(|T|)`, and pixels where `A == 0` equal `0.0 m`

#### Scenario: Binary pupil preserves seeded reproducibility
- **GIVEN** two identically seeded dataset instances initialized with default binary `{0.0, 1.0}` circular pupils (`Nres = 16`, `D = 1.0 m`)
- **WHEN** three consecutive batches are drawn from each dataset
- **THEN** all `opd` tensors are finite, zero outside the circular support, zero-mean over the pupil, and bit-for-bit identical across both seeded runs

### Requirement: Non-Scintillated Batch Pupil Support Mask
When atmospheric scintillation is disabled (`Scintillation = False`), dataset batches SHALL emit the binary `{0.0, 1.0}` support mask `(pupil > 0)` of shape `(B, Nres, Nres)` in `batch["pupil"]` so downstream sensors multiplying `wfs.pupil * batch["pupil"]` apply smooth instrument pupil apodizations once rather than squaring them.

#### Scenario: Closed-loop sensor evaluation with dataset batch pupil applies smooth spider pupil once
- **GIVEN** an atmospheric dataset with `Scintillation = False` and a wavefront sensor (`useNoise = False`), both configured with the same continuous spidered pupil `A` `(16, 16)`
- **WHEN** a batch is drawn from the dataset and `wfs(batch["opd"], batch["pupil"])` is compared against `wfs(batch["opd"])`
- **THEN** `batch["pupil"]` contains only values in `{0.0, 1.0}` matching `(A > 0)`, and the two propagated detector frames match within `atol = 1e-6`
