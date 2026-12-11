# `Temporal` — differentiable temporal dynamics

Continuous-time event-driven Zero-Order-Hold (ZOH) deformable mirror dynamics
(`MarkovZOHActuatorEngine`, `ZOHExposureOutput`), causal CACAO
latest-frame-wins stochastic RTC latency with exact $O(T)$ tridiagonal Markov
Gaussian KL divergence (`DropStaleRTCDelay`), phantom-knot Catmull-Rom
interpolation (`catmull_rom_weights`, `catmull_rom_interp`), and physical-time
$C^1$ non-uniform cubic Hermite epoch schedules with 1st-order tangent
influence-function interpolation (`DMEpochSchedule`).

```{eval-rst}
.. automodule:: AI4AO.Temporal
   :members:
   :show-inheritance:
```
