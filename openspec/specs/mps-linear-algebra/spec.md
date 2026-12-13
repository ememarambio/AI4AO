# mps-linear-algebra Specification

## Purpose

Ensures rectangular pseudoinverse and least-squares operations across wavefront sensor reconstruction matrices, modal projectors, gradient-descent reconstructors, digital-twin calibrators, and PSF sampling utilities execute without Metal 32 KB threadgroup-memory fallback warnings on MPS while preserving device placement, floating precision, and autograd differentiability.

## Requirements

### Requirement: Warning-free MPS pseudoinverse and least-squares execution above 32 KB
Pseudoinverse and least-squares projections used in interaction-matrix inversion, modal OPD projection, tip-tilt removal, and PSF sampling estimation SHALL execute without `linalg.svd` threadgroup-memory `UserWarning` emissions on `mps` even when the input matrix exceeds `32,768` bytes, returning finite tensors on the caller's device and floating dtype matching CPU results.

#### Scenario: Interaction-matrix reconstruction and modal projection on MPS exceed 32 KB cleanly
- **GIVEN** an interaction matrix `(nModes, Npix, Npix)` or modal OPD basis `(nModes, Nres, Nres)` on `mps` whose flattened 2-D matrix `(nModes, N_flat)` exceeds `32,768` bytes (e.g., `32` modes on a `32 x 32` detector grid in `float32`)
- **WHEN** `wfs.BuildReconstructionMatrix(modes)`, `Trainer` modal projector setup, `GDReconstructor` modal projection, or `TwinCalibrator` static/tip-tilt projection runs under `warnings.catch_warnings(record=True)`
- **THEN** zero `linalg.svd` threadgroup-memory `UserWarning` warnings are emitted, the resulting projection or reconstruction matrix has shape `(N_flat, nModes)` on `mps` with `dtype == torch.float32`, and its entries match the CPU `float32` pseudoinverse within `rtol=1e-5, atol=1e-6`

### Requirement: Autograd differentiability through MPS-routed pseudoinverse projections
When an OPD or matrix operand on `mps` exceeding `32,768` bytes participates in an autograd graph through a pseudoinverse projection (such as differentiable piston/tip/tilt removal on masked pupils), backward propagation SHALL produce finite, non-NaN gradients matching CPU autograd gradients.

#### Scenario: Differentiable tip-tilt removal and large-matrix pseudoinverse backward on MPS
- **GIVEN** a `float32` matrix `A` of shape `(3, 4096)` (`49,152 > 32,768` bytes) or a batch of OPD maps `(B, Nres, Nres)` in meters with `requires_grad=True` on `mps` over a partially illuminated circular or obstructed pupil mask
- **WHEN** a scalar loss on the pseudoinverse-projected output is backpropagated via `.backward()`
- **THEN** no `linalg.svd` fallback `UserWarning` is emitted, all input gradients are finite (`non-NaN`) on `mps`, and the gradients match CPU `float32` autograd gradients within `rtol=1e-4, atol=1e-6`
