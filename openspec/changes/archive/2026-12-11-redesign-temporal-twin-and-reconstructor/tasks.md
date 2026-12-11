# Tasks

## 1. MPS Baseline Merge and Dtype-Clean Optical/Spectral Foundation

- [x] 1.1 Merge `feat/mps-compatibility` into the active branch without pulling any `feat/shwfs` files, resolving overlaps in `AI4AO/TorchPropagator.py`, `AI4AO/Trainer.py`, `AI4AO/InfinitePhaseScreen.py`, `AI4AO/Utils.py`, and `AI4AO/__init__.py` while preserving dynamic `float32`/`float64` and `complex64`/`complex128` propagation, and verify baseline `pytest tests/test_utils.py tests/test_torch_propagator.py tests/test_infinite_phase_screen.py` passes
- [x] 1.2 Remove hardcoded `torch.float32` casts in `AI4AO/PSD.py` (`GetSpatialFrequencies` and frequency-grid helpers) and add exact discrete-equivalent ZOH + exposure transfer-function helpers, paired with analytical frequency-response and `float64` `torch.autograd.gradcheck` tests in `tests/test_temporal.py`

## 2. Continuous-Time ZOH Actuator Engine, CACAO Preemption Delay, and Hermite Epoch Schedules

- [x] 2.1 Implement `MarkovZOHActuatorEngine` in `AI4AO/Temporal.py` (retiring `DifferentiableDelayLine` and `DMSettlingFilter`, and updating `AI4AO/__init__.py`) with 1st-order `tau_rise >= 0` (including exact instantaneous `tau_rise = 0`), opt-in 2nd-order `(omega_0, zeta)` resonance, opt-in `P`-term Prony viscoelastic creep `(alpha_p, tau_p)`, and piecewise analytical `(a_exp_mean, a_exp_var, a_nodes)` outputs
- [x] 2.2 Add `float64` analytical 10,000-point ODE quadrature comparison tests (`atol = 1e-12`, zero pre-echo), `torch.autograd.gradcheck` tests across 1st-order, 2nd-order, Prony creep, and near-critical transitions, and `float32` MPS/device-dtype guard tests in `tests/test_temporal.py`
- [x] 2.3 Implement `DropStaleRTCDelay` in `AI4AO/Temporal.py` with hard dead-time floor `d_t >= tau_min > 0`, optional positive stall-spike injection, CACAO latest-frame-wins smooth preemption gating `g_m`, and exact `O(T)` tridiagonal Markov Gaussian `kl_divergence(m, s, r)`, paired with stationary moment, preemption, variance-collapse-free KL (`atol = 1e-12`), and `float64` `gradcheck` tests in `tests/test_temporal.py`
- [x] 2.4 Upgrade `catmull_rom_interp` (linear phantom boundary knots) and `DMEpochSchedule` (physical-time non-uniform $C^1$ cubic Hermite `.at_time(t)`, active dynamic parameter slots, and 1st-order tangent IF interpolation `forward_at_time(t, a)`), verify linear reproduction (`atol = 1e-10`), non-uniform knot derivative continuity (`rtol = 1e-5`), and tangent IF `gradcheck` in `tests/test_temporal.py`, and document the updated primitives in `docs/api/Temporal.md`

## 3. WFS Sub-Exposure Rolling-Shutter Readout and Differentiable Sub-Frame Atmosphere

- [x] 3.1 Add opt-in batched `Q`-node sub-exposure quadrature and sCMOS detector-row rolling-shutter readout blending (`shutter_mode` in `{"global", "rolling_unidirectional", "rolling_dual_half"}`, `Delta_tau_roll` in `frames`) prior to single-pass `AddNoise` on `WFS` in `AI4AO/TorchPropagator.py`, keeping default `Q = 1, shutter_mode = "global"` bit-identical
- [x] 3.2 Add analytical center-vs-edge step-response shear tests, masked-pupil (`centralObstruction` + half-pupil mask) finite-gradient tests, and `float64`/`complex128` `torch.autograd.gradcheck` tests across `PyramidWFS`, `ZernikeWFS`, and `FocalPlaneWFS` in `tests/test_torch_propagator.py` and `tests/test_differentiability.py`
- [x] 3.3 Add non-mutating continuous sub-frame time/wind Fourier shift evaluation (`at_offset(delta_t, wind=None)`) on top of `int64` subpixel torus counters in `AI4AO/InfinitePhaseScreen.py`, and verify `delta_t = 0` agreement (`atol = 1e-7 m`), persistent `int64` state invariance, MPS `float32` execution, and `float64` `gradcheck` wrt `delta_t` and wind velocity in `tests/test_infinite_phase_screen.py`

## 4. Unbiased Variational and Closed-Loop Instrumental-Variables Twin Calibration

- [x] 4.1 Upgrade `DynamicTwinCalibrator.fit_stream_variational` (Path A) in `AI4AO/DynamicTwinCalibrator.py` to use `MarkovZOHActuatorEngine`, `DropStaleRTCDelay` tridiagonal Markov posteriors `(m, s, r)`, calibrated Poisson + read-out noise variance ELBO weighting, and Split-Graph Adjoint Chunking (`1x` `build_epoch_if` per epoch per Adam step without severing cross-chunk actuator state gradients)
- [x] 4.2 Verify Path A cross-chunk gradient equivalence against unchunked backpropagation (`rtol = 1e-5`), `MakeZonalModes` call-count upper bound (`<= K` per iteration), and joint recovery of DM drift, `tau_rise`, and AR(1) `(mu_tau, alpha, sigma_tau)` without posterior variance collapse in `tests/test_dynamic_twin_calibrator.py`
- [x] 4.3 Upgrade `ProbeLagAccumulator`, `expected_lag_kernel` (row-resolved rolling-shutter lag kernel `(L_max + 1, H_det, 1)`), and `DynamicTwinCalibrator.fit_lag_demodulated` (Path B) with full-modal command-probe covariance `G_z(d)`, SVD-reduced closed-loop IV forward matching, active RTC POL probe cancellation helper, and distinct `sigma_z_marginal` / `sigma_z_innov` outputs
- [x] 4.4 Add multi-mode rotated-DM (`nProbes < nModes`) closed-loop turbulence calibration tests in `tests/test_dynamic_twin_calibrator.py` verifying elimination of closed-loop integrator rebound bias and recovery of `(rotationAngle, mu_tau, tau_rise)` under dual-half rolling-shutter skew, and update `docs/api/DynamicTwinCalibrator.md` and `docs/guide/calibration.md`

## 5. TemporalPOLReconstructor, Small-Gain Synthesis, and On-Sky Closed-Loop BPTT

- [x] 5.1 Implement `TemporalPOLReconstructor` in `AI4AO/Temporal.py` (`1x` spatial MVM `R_spatial`, compact modal POL cancellation `G_modal`, structured boiling + low-rank wind + damped AR(2) vibration predictor, asynchronous slow-sensor delayed-boxcar `update_slow(s_slow, boxcar_steps, staleness)`, `direct_command = True`, and `export_cacao_matrices`)
- [x] 5.2 Implement Stage 1 discrete-equivalent spectral / POL synthesis with the differentiable Small-Gain $\mathcal{H}_\infty$ barrier `max_omega sigma_max(Q * Delta_G_max) <= gamma_sg < 1` and wire `DynamicTwinCalibrator.step_online` to refresh the full `TemporalPOLReconstructor` online
- [x] 5.3 Add tests in `tests/test_temporal.py` and `tests/test_dynamic_twin_calibrator.py` verifying Small-Gain closed-loop stability under severe sky optical-gain/settling mismatch (`g = 1.35`), `>= 20%` residual `nm` RMS reduction over static `R_0` on wind + vibration, asynchronous `PyramidWFS` + slow `ZernikeWFS` delayed-boxcar convergence (`< 15 nm` low-order RMS), CACAO matrix export equivalence (`atol = 1e-6`), and `step_online` outperforming both frozen `R_0` and static-only `R_k`
- [x] 5.4 Upgrade `AI4AO/Trainer.py` with `MarkovZOHActuatorEngine` + `DropStaleRTCDelay` support, `StepDraw`-synchronized latency draws across `train_many`, frozen-twin `.grad` isolation, stateful `model.reset()` / `direct_command` handling, and `rollout_mode="on_sky"` post-burn-in science-residual + `a_exp_var` + slew-penalty BPTT (keeping default scalar `delay` and `bptt=False` bit-identical), verify with `float64` finite-difference, zero-grad guard, and MPS `float32` tests in `tests/test_trainer.py`, and update `docs/api/Temporal.md` and `docs/guide/training.md`

## 6. End-to-End Tutorial Update and Full-Suite Integration Verification

- [x] 6.1 Update `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration_params.py` and `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration.ipynb` to showcase `MarkovZOHActuatorEngine`, `DropStaleRTCDelay`, sCMOS rolling-shutter `PyramidWFS`, unbiased Path A & Path B twin calibration, and online `TemporalPOLReconstructor` refresh, and verify all notebook code cells and `tests/test_docs_examples.py` execute cleanly
- [x] 6.2 Run the full repository test suite (`pytest`) on CPU and MPS (when available) alongside `openspec validate "redesign-temporal-twin-and-reconstructor" --strict` and verify zero regressions or unexpected `float64`-on-MPS casts

## Workflow follow-up

- Sync delta specs and archive `redesign-temporal-twin-and-reconstructor` via `openspec archive` once all tasks and `pytest` checks pass.
