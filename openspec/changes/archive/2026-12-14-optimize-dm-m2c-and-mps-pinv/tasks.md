# Tasks

## 1. DeformableMirror `MakeZernikeM2C` Double-Precision Gram Solver

- [x] 1.1 Update `DeformableMirror.MakeZernikeM2C(self, nModes=None, rcond=1e-5)` and its docstring in `AI4AO/DeformableMirror.py` to validate `rcond`, compute the scale-normalized `float64` symmetric Gram eigensolve (`torch.linalg.eigh`, using CPU `float64` when `dm.device` is `mps` and native `float64` on `cpu`/`cuda`), handle all-zero influence matrices safely, and verify existing `pytest tests/test_deformable_mirror.py` passes
- [x] 1.2 Add unit tests in `tests/test_deformable_mirror.py` covering `float64` Moore-Penrose `pinv` parity (`atol=1e-5`), resolution-independent mode retention when `eps_f32 * N_pupil > sv_min / sv_max`, dead-actuator zeroing (`<= 1e-6`), `rcond` validation (`ValueError` on negative or non-finite values), and zero `linalg.svd` fallback warnings on `mps` (`pytest tests/test_deformable_mirror.py` on CPU and `AI4AO_TEST_DEVICE=mps`)

## 2. MPS Threadgroup-Safe `pinv` and `lstsq` Helpers and Module Adoption

- [x] 2.1 Implement `mps_safe_pinv` and `mps_safe_lstsq` (`_MPS_SVD_THREADGROUP_LIMIT_BYTES = 32768`) in `AI4AO/Utils.py`, adopt `mps_safe_lstsq` in `Utils.estimate_psf_sampling`, and add unit + autograd/`gradcheck` tests in `tests/test_utils.py` verifying warning-free `> 32 KB` MPS execution, CPU parity, finite gradients on masked inputs, and `float64` `torch.autograd.gradcheck` (`pytest tests/test_utils.py` on CPU and `AI4AO_TEST_DEVICE=mps`)
- [x] 2.2 Route the remaining 7 `torch.linalg.pinv` call sites in `AI4AO/TorchPropagator.py` (`WFS.BuildReconstructionMatrix`), `AI4AO/Trainer.py` (`Trainer._modal_projector`), `AI4AO/GDReconstructor.py` (`mode_scale_from_dataset`, `_project_to_dm`), and `AI4AO/TwinCalibrator.py` (`_init_static_opd`, `_remove_tiptilt`, `_remove_static_tiptilt`) through `mps_safe_pinv`, and verify warning-free `> 32 KB` execution plus differentiable `_remove_tiptilt` finite gradients on masked pupils via `pytest tests/test_torch_propagator.py tests/test_trainer.py tests/test_gd_reconstructor.py tests/test_twin_calibrator.py` on CPU and `AI4AO_TEST_DEVICE=mps`

## 3. End-to-End Integration Verification

- [x] 3.1 Run an end-to-end `DeformableMirror.MakeZernikeM2C` + `ShackHartmannWFS.BuildReconstructionMatrix` high-order smoke check (above 32 KB) under `warnings.catch_warnings(record=True)` alongside the fast CPU and MPS pytest suites (`pytest tests/ -m "not slow"`) to verify zero `linalg.svd` threadgroup-memory warnings and zero regressions
