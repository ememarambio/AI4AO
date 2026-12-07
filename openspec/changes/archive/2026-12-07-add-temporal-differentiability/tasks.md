# Tasks

## 1. Double-Precision Optical Backbone Cleanliness and Fractional Delay Primitives

- [x] 1.1 Update `AI4AO/DeformableMirror.py` and `AI4AO/TorchPropagator.py` to propagate module real/complex dtypes dynamically under `.double()` (`float64`/`complex128`) without changing default `float32` outputs; verify bit-identical `float32` behavior, masked/partially illuminated pupil `non-NaN` gradients, and `float64`/`complex128` `torch.autograd.gradcheck` via `pytest tests/test_deformable_mirror.py tests/test_torch_propagator.py tests/test_differentiability.py -k "double or gradcheck or gradient"`.
- [x] 1.2 Create `AI4AO/Temporal.py` (re-exported in `AI4AO/__init__.py`) implementing `catmull_rom_weights`, `catmull_rom_interp`, and `DifferentiableDelayLine` (out-of-place `(B, D_max, *S)` buffer supporting scalar, `(B,)`, and per-step fractional lags); verify integer-lag bit-identity with `Utils.DelayLine`, $C^1$ derivative continuity across integer frame boundaries, and `float64` `torch.autograd.gradcheck` via `pytest tests/test_temporal.py -k "catmull or delay_line"`.
- [x] 1.3 Implement `MeanRevertingDelay` in `AI4AO/Temporal.py` (reparameterized stationary AR(1)/OU process, smooth `[0, tau_max]` bounds, and closed-form Gaussian AR(1) KL divergence) and create `docs/api/Temporal.md` (linked in `docs/api/index.md`); verify stationary rollout moments, zero-KL identity at the prior, and `float64` `torch.autograd.gradcheck` via `pytest tests/test_temporal.py -k "mean_reverting or kl"`.

## 2. DM Actuator Settling Dynamics and Epoch-Scheduled DM Trajectories

- [x] 2.1 Implement `DMSettlingFilter` in `AI4AO/Temporal.py` (out-of-place 1st-order exponential settling $a_t = (1 - \beta)a_{t-1} + \beta u_t$ with global or per-actuator $\beta \in (0, 1]$); verify analytical exponential step response, `beta = 1.0` static DM equivalence, masked-pupil `non-NaN` gradients, and `float64` `torch.autograd.gradcheck` via `pytest tests/test_temporal.py -k "settling"`.
- [x] 2.2 Implement `DMEpochSchedule` in `AI4AO/Temporal.py` (configurable subset of DM geometry, global/per-actuator `sign`/`moffatParameter`/`mechCoupling`, and settling `beta`, `1x MakeZonalModes()` per epoch, random-walk prior, and post-fit Catmull-Rom `.at_time(t)` evaluation) and document both classes in `docs/api/Temporal.md`; verify single-IF-per-epoch execution, knot/midpoint `.at_time(t)` accuracy, annular/half-occluded pupil `non-NaN` gradients, and `float64`/`complex128` multi-step optical `gradcheck` via `pytest tests/test_temporal.py tests/test_differentiability.py -k "epoch or temporal"`.

## 3. Dynamic Twin Calibration and Live Reconstructor Refresh

- [x] 3.1 Create `AI4AO/DynamicTwinCalibrator.py` (re-exported in `AI4AO/__init__.py`) implementing Path A (`fit_stream_variational`: chunked state-carried forward unroll, diagonal Gaussian variational `(m_t, s_t)` delay posteriors, analytical AR(1) KL + random-walk regularization); verify synthetic unsettled bench stream recovery of drifting DM misregistration, mean delay `mu_tau`, settling `beta`, and strictly positive `sigma_tau` via `pytest tests/test_dynamic_twin_calibrator.py -k "variational"`.
- [x] 3.2 Implement Path B (`ProbeLagAccumulator`, `fit_lag_demodulated` with 9-node Gauss-Hermite expected lag kernel and per-probe optical-gain nuisances, `rebuild_reconstruction_matrix` with optional `enable_grad`, and `step_online`) in `AI4AO/DynamicTwinCalibrator.py`, and document `DynamicTwinCalibrator` in `docs/api/DynamicTwinCalibrator.md`, `docs/api/index.md`, and `docs/guide/calibration.md`; verify Gauss-Hermite kernel `float64` `gradcheck`, unbiased turbulent closed-loop lag/geometry recovery, and multi-epoch online `R_k` hot-swaps outperforming frozen `R_0` via `pytest tests/test_dynamic_twin_calibrator.py -k "probe or online"`.

## 4. Trainer BPTT Integration, Tutorial Notebook, and End-to-End Verification

- [x] 4.1 Add opt-in `bptt=False`, `checkpoint_wfs=False`, `dm_settling=None`, and `DifferentiableDelayLine` / `MeanRevertingDelay` `delay` support to `AI4AO/Trainer.py` (`closed_loop_loss`, `train_many`, `train`, `_rollout`, `evaluate_many`, `evaluate`) and document the temporal options in `docs/guide/training.md`; verify bit-identical `bptt=False` losses, `checkpoint_wfs=True` gradient parity, and `float64` finite-difference vs. `bptt=True` cross-step gradient agreement via `pytest tests/test_trainer.py -k "bptt or stochastic"`.
- [x] 4.2 Author `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration_params.py` and `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration.ipynb` demonstrating an ALPAO-style drifting DM with stochastic subsystem latency, Path A unsettled characterization, and Path B closed-loop `R_k` updates; verify notebook code cells execute without error on small budgets and doctest/doc examples pass via `pytest tests/test_docs_examples.py`.
- [x] 4.3 Run the full test suite (`pytest tests/`) and `openspec validate "add-temporal-differentiability" --strict` to confirm all unit, autograd, documentation, and end-to-end checks pass cleanly.

## Workflow follow-up

- Sync specs and archive `add-temporal-differentiability` once `openspec validate` and `pytest` pass cleanly.
