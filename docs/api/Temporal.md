# `Temporal` — differentiable temporal dynamics and POL control

Continuous-time event-driven Zero-Order-Hold (ZOH) deformable mirror dynamics
(`MarkovZOHActuatorEngine`, `ZOHExposureOutput`), causal CACAO
latest-frame-wins stochastic RTC latency with exact $O(T)$ tridiagonal Markov
Gaussian KL divergence (`DropStaleRTCDelay`), phantom-knot Catmull-Rom
interpolation (`catmull_rom_weights`, `catmull_rom_interp`), physical-time
$C^1$ non-uniform cubic Hermite epoch schedules with 1st-order tangent
influence-function interpolation (`DMEpochSchedule`), and modal-space
Pseudo-Open-Loop temporal reconstruction with Small-Gain $\mathcal{H}_\infty$
synthesis, asynchronous delayed-boxcar slow-sensor fusion, and CACAO LTI matrix
export (`TemporalPOLReconstructor`, `CACAOExport`, `eval_exported_cacao`,
`small_gain_envelope`, `synthesize_temporal_pol_reconstructor`).

```{eval-rst}
.. automodule:: AI4AO.Temporal
   :members:
   :show-inheritance:
```
