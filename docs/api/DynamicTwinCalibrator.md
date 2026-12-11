# `DynamicTwinCalibrator` — dynamic twin calibration and online refresh

Split-graph adjoint chunked variational ELBO calibration on unsettled
command/frame streams using `MarkovZOHActuatorEngine`, `DropStaleRTCDelay`
tridiagonal Markov posteriors `(m, s, r)`, and calibrated Poisson + read-out
noise variance (`fit_stream_variational`), paired with constant-memory
closed-loop lag-resolved probe demodulation (`ProbeLagAccumulator`),
active POL probe cancellation (`cancel_probe_pol`), row-resolved rolling-shutter
expected ZOH lag kernels (`expected_lag_kernel`), SVD-reduced instrumental
variables (`fit_lag_demodulated`), and online reconstructor hot-swapping
(`step_online`, `rebuild_reconstruction_matrix`).

```{eval-rst}
.. automodule:: AI4AO.DynamicTwinCalibrator
   :members:
   :show-inheritance:
```
