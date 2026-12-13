# Proposal

## Why

On Apple Silicon (`mps`) and high-order adaptive-optics simulations such as ULTIMATE-Subaru (`64 x 64` DM with `3,260` active actuators on a `256 x 256` pupil grid, `671 MB` influence matrix), `DeformableMirror.MakeZernikeM2C` triggers a PyTorch Metal `linalg.svd` 32 KB threadgroup-memory fallback warning, spends ~25 s computing a full `3260 x 51468` `float32` CPU SVD while materializing a 671 MB throwaway `inv_IF` tensor, and silently truncates 170 valid high-order DM modes because `float32` `pinv` scales its cutoff with the pupil pixel count `N`. The remaining `torch.linalg.pinv` and `torch.linalg.lstsq` sites across `AI4AO` hit the same `> 32,768 bytes` MPS `linalg.svd` fallback warning on realistic AO grids.

## What Changes

- Replace the full rectangular `torch.linalg.pinv(self.IF[:, self.pupil])` in `DeformableMirror.MakeZernikeM2C` with a scale-normalized `float64` symmetric Gram-matrix eigensolver (`(Fn @ Fn.T)^+ @ (Fn @ Zn.T)` via `torch.linalg.eigh`, running on CPU `float64` when `dm.device` is `mps` and on-device `float64` for `cpu`/`cuda`), eliminating the `N x M` intermediate allocation, cutting ULTIMATE-Subaru solve time ~3x (`~24.8 s -> ~8.8 s`, `< 0.02 s` for `<= 500` actuators), and matching exact `float64` Moore-Penrose `pinv` to `~1e-13`.
- Add an optional `rcond: float = 1e-5` keyword argument to `DeformableMirror.MakeZernikeM2C(nModes=None, rcond=1e-5)` so singular-value truncation is independent of pupil grid resolution `Nres`, preserves all physical DM modes (`sv_min / sv_max >= 7e-4` across repository instruments), and cleanly zeroes dead or unilluminated actuators.
- Introduce MPS-safe linear-algebra wrappers in `AI4AO.Utils` (`pinv` and `lstsq` routing matrices exceeding Metal's 32,768-byte threadgroup limit to CPU while preserving dtype, device, and autograd graphs) and adopt them across all remaining `torch.linalg.pinv` / `torch.linalg.lstsq` call sites in `TorchPropagator`, `Trainer`, `GDReconstructor`, `TwinCalibrator`, and `Utils`.

## Capabilities

### New Capabilities
- `deformable-mirror`: Modal-to-command (`MakeZernikeM2C`) Zernike projection accuracy, resolution-independent singular-value conditioning (`rcond`), dead-actuator handling, and device/dtype invariants for `DeformableMirror`.
- `mps-linear-algebra`: Warning-free, autograd-compatible MPS execution for rectangular pseudoinverse and least-squares operations exceeding Metal's 32 KB threadgroup shared-memory limit across calibration, reconstruction, and evaluation modules.

### Modified Capabilities
<!-- None: existing shack-hartmann-wfs requirements are unchanged. -->

## Impact

- **Core modules**:
  - `AI4AO/DeformableMirror.py`: `DeformableMirror.MakeZernikeM2C(self, nModes=None, rcond=1e-5)` implementation and docstring (backwards-compatible default signature).
  - `AI4AO/Utils.py`: Internal/utility MPS-safe `pinv` (and `lstsq` guard inside `estimate_psf_sampling`) for tensors on `mps` above 32,768 bytes.
  - `AI4AO/TorchPropagator.py` (`WFS.BuildReconstructionMatrix`), `AI4AO/Trainer.py` (`Trainer._modal_projector`), `AI4AO/GDReconstructor.py` (`mode_scale_from_dataset`, `_project_to_dm`), `AI4AO/TwinCalibrator.py` (static OPD projection and `_remove_tiptilt` / `_remove_static_tiptilt`): Route `torch.linalg.pinv` calls through the MPS-safe helper with no public API changes.
- **Tests**:
  - `tests/test_deformable_mirror.py`: Float64 ground-truth parity, resolution-independent mode retention, dead-actuator zeroing, `rcond` validation, and warning-free MPS execution tests for `MakeZernikeM2C`.
  - `tests/test_utils.py`: Warning-free MPS execution, CPU parity, and autograd backward verification for the MPS-safe `pinv`/`lstsq` helpers.
- **Dependencies**: None (pure PyTorch).
