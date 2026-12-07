# Proposal

## Why

`AI4AO`'s current calibration and training pipelines assume static hardware physics and fixed, non-differentiable loop delays: `TwinCalibrator` fits a single time-invariant snapshot of the deformable mirror (DM) and wavefront sensor (WFS) from settled push-pull pokes, `Utils.DelayLine` indexes a Python `deque` with `math.floor`, and `Trainer.closed_loop_loss` severs gradients across loop iterations (`z_output.detach()`). Real adaptive optics hardware—such as voice-coil / silicone-membrane DMs (e.g., ALPAO `16x16`) whose coupling, stroke, and alignment drift on `10–30 s` thermal timescales, and software/camera/RTC links whose latencies fluctuate stochastically around a mean—requires temporal differentiability so digital twins can be fitted over time, reconstruction matrices (`R(t)`) can be refreshed online without interrupting closed-loop operation, and reconstructors can be trained and evaluated through realistic temporal dynamics.

## What Changes

- Add composable differentiable temporal primitives in `AI4AO/Temporal.py` (re-exported in `AI4AO/__init__.py`):
  - `catmull_rom_weights` and `catmull_rom_interp`: $C^1$-continuous 4-tap interpolating cubic kernel that matches exact discrete indexing at integer knots while providing continuous, non-vanishing derivatives across integer frame boundaries.
  - `DifferentiableDelayLine` (`nn.Module`): tensor-backed history buffer `(B, D_max, *signal_shape)` supporting scalar, per-batch `(B,)`, or time-varying fractional delays $\tau_t \in [0, D_{\max} - 2]$ per subsystem link (`RTC -> DM`, `WFS -> RTC`, or lumped `cmd -> WFS`), matching `Utils.DelayLine` bit-identically at integer lags.
  - `MeanRevertingDelay` (`nn.Module`): reparameterized stationary AR(1) / discrete Ornstein-Uhlenbeck process $z_t = (1 - \alpha)\mu_z + \alpha z_{t-1} + \sigma_z \epsilon_t$ mapped smoothly into $[0, \tau_{\max}]$ via scaled sigmoid, with analytical Gaussian AR(1) KL-divergence helpers.
  - `DMSettlingFilter` (`nn.Module`): optional 1st-order actuator settling dynamics $a_t = (1 - \beta)a_{t-1} + \beta u_t$ supporting global scalar or per-actuator `(totalAct,)` settling rates $\beta \in (0, 1]$ (`beta = 1` recovers instantaneous response).
  - `DMEpochSchedule` (`nn.Module`): piecewise-constant epoch parameterization $\theta_k$ over any configurable subset of `DeformableMirror` parameters (relay geometry `rotationAngle`, `grid_shift`, `radialScaling`, `tangentialScaling`, `anamorphosisAngle`; intrinsic global or per-actuator `sign`, `moffatParameter`, `mechCoupling`; plus settling `beta`) requiring only `1x MakeZonalModes()` per epoch, paired with a random-walk smoothness prior across epochs and a post-fit $C^1$ Catmull-Rom `.at_time(t)` trajectory evaluator.
- Add `DynamicTwinCalibrator` (and streaming helper `ProbeLagAccumulator`) in `AI4AO/DynamicTwinCalibrator.py` (re-exported in `AI4AO/__init__.py`), wrapping an existing `(wfs, dm)` pair (with `wfs` held static in v1) to support two Regime-A calibration workflows:
  - **Path A — Direct Variational Frame-Series Fit (`fit_stream_variational`)**: chunked time-series forward unroll on unsettled bench / internal-source streams `(commands[0:T], frames[0:T])` using a diagonal Gaussian variational posterior $q(z_t) = \mathcal{N}(m_t, s_t^2)$ under the AR(1) KL prior to jointly recover per-frame latent delays $\hat{\tau}_{1:T}$, AR(1) hyperparameters $(\mu_\tau, \alpha, \sigma_\tau)$, DM settling $\beta$, and epoch DM states $\theta_{1:K}$ without MAP variance collapse.
  - **Path B — Streaming Lag-Resolved Probe Demodulation (`ProbeLagAccumulator` + `fit_lag_demodulated` / `step_online`)**: constant-memory cross-correlation $H_k(\ell) = \frac{1}{W}\sum_t (I_t - \bar{I}) p_{t-\ell}^\top$ across lags $\ell = 0, \dots, L_{\max}$ for `10–30 s` closed-loop windows under atmospheric turbulence with known white dither probes $p_t$, fitting $\theta_k$ (plus per-probe Pyramid optical-gain scalars), delay moments $(\mu_\tau, \sigma_\tau)$, and DM settling $\beta_k$, then rebuilding and hot-swapping the linear reconstruction matrix `R_k` (`wfs.BuildReconstructionMatrix`, differentiably or graph-free).
- Add opt-in, non-breaking temporal hooks and double-precision cleanliness in existing core modules:
  - `AI4AO/Trainer.py`: accept `DifferentiableDelayLine` / `MeanRevertingDelay` in `delay`, optional `dm_settling: DMSettlingFilter | None = None`, and opt-in `bptt: bool = False` (with optional `checkpoint_wfs: bool = False` for VRAM-bounded multi-step backpropagation through time), while keeping default scalar `delay` and `bptt=False` bit-identical.
  - `AI4AO/DeformableMirror.py` and `AI4AO/TorchPropagator.py`: preserve `float64` / `complex128` dtypes dynamically when modules are cast with `.double()` so temporal optical chains pass `torch.autograd.gradcheck` on masked and partially illuminated pupils.
- Deliver unit, analytical, masked-pupil gradient safety, `float64`/`complex128` `torch.autograd.gradcheck`, and synthetic drift/jitter recovery tests (`tests/test_temporal.py`, `tests/test_dynamic_twin_calibrator.py`, plus additions to `tests/test_differentiability.py` and `tests/test_trainer.py`), an end-to-end tutorial notebook (`Tutorials/Advanced/SystemDesign/DynamicTwinCalibration.ipynb` + params file), and Sphinx documentation (`docs/api/Temporal.md`, `docs/api/DynamicTwinCalibrator.md`, and guide/index links).

## Capabilities

### New Capabilities
- `temporal-differentiability`: Differentiable fractional and mean-reverting stochastic subsystem delay lines, 1st-order DM settling dynamics, epoch-scheduled time-varying DM trajectories, variational and probe-demodulated dynamic twin calibration with online reconstruction-matrix updates, and opt-in multi-step closed-loop BPTT in `Trainer`.

### Modified Capabilities
<!-- No existing specs in openspec/specs/ are modified; Shack-Hartmann WFS and all existing public APIs remain backward-compatible. -->

## Impact

- **New modules**:
  - `AI4AO/Temporal.py` (`catmull_rom_weights`, `catmull_rom_interp`, `DifferentiableDelayLine`, `MeanRevertingDelay`, `DMSettlingFilter`, `DMEpochSchedule`).
  - `AI4AO/DynamicTwinCalibrator.py` (`ProbeLagAccumulator`, `DynamicTwinCalibrator`).
- **Updated modules (backward-compatible)**:
  - `AI4AO/__init__.py` (re-export core public classes from `Temporal` and `DynamicTwinCalibrator`).
  - `AI4AO/Trainer.py` (opt-in `delay` module/process support, `dm_settling=None`, `bptt=False`, `checkpoint_wfs=False` in `closed_loop_loss`, `train_many`, `train`, `_rollout`, `evaluate_many`, `evaluate`).
  - `AI4AO/DeformableMirror.py` and `AI4AO/TorchPropagator.py` (dynamic `dtype` propagation instead of hardcoded `torch.float32`/`torch.cfloat` when cast to `float64`/`complex128`, plus optional `enable_grad` flag on `rebuild_reconstruction_matrix`-style paths).
- **Untouched existing modules**: `AI4AO/Utils.py` (`DelayLine` kept intact), `AI4AO/TwinCalibrator.py`, `AI4AO/PyramidWFS.py`, `AI4AO/ZernikeWFS.py`, `AI4AO/FocalPlaneWFS.py`, `AI4AO/Coronagraph.py`, `AI4AO/PhaseDataset.py`, `AI4AO/InfinitePhaseScreen.py`.
- **Tests, Tutorials & Docs**:
  - `tests/test_temporal.py`, `tests/test_dynamic_twin_calibrator.py`, and targeted additions in `tests/test_differentiability.py` and `tests/test_trainer.py`.
  - `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration.ipynb` and `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration_params.py`.
  - `docs/api/Temporal.md`, `docs/api/DynamicTwinCalibrator.md`, `docs/api/index.md`, and `docs/guide/calibration.md`.
- **Dependencies**: None added (uses existing `torch`, `numpy`, `matplotlib`, and `pytest`).
