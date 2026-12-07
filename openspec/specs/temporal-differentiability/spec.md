# temporal-differentiability Specification

## Purpose

Provides end-to-end temporal differentiability for adaptive optics digital twins, including $C^1$-smooth fractional and mean-reverting stochastic subsystem delays, 1st-order deformable mirror settling dynamics, epoch-scheduled time-varying DM physics, variational and probe-demodulated dynamic twin calibration with online reconstruction-matrix updates, and opt-in multi-step closed-loop BPTT.

## Requirements

### Requirement: Differentiable Fractional Subsystem Delay Line
The system SHALL buffer sequential tensor signals in shape `(B, D_max, *S)` and read out delayed values at continuous fractional lag `tau` in `frames` (`0 <= tau <= D_max - 2`) using a $C^1$-continuous 4-tap interpolating cubic kernel. It SHALL accept scalar, `(B,)`, or per-step tensor lags on any subsystem link while reproducing exact discrete FIFO lookup at integer lags.

#### Scenario: Integer lag matches discrete FIFO delay line
- **GIVEN** a sequence of 10 random command tensors of shape `(4, 8)` pushed through both the fractional delay line (`D_max = 6`) and the discrete `DelayLine` at integer lags `tau = 0.0`, `1.0`, and `3.0 frames`
- **WHEN** delayed outputs are read at every step
- **THEN** outputs match the discrete `DelayLine` within `atol = 1e-7`

#### Scenario: First derivative wrt lag is continuous across integer frame boundaries
- **GIVEN** a smooth sinusoidal signal buffered in `float64` with `D_max = 6`
- **WHEN** `read(tau)` is differentiated wrt `tau` at `tau = 1.9999 frames` and `tau = 2.0001 frames`
- **THEN** both gradients are finite, non-zero, and agree within `rtol = 1e-2`

#### Scenario: Double-precision gradcheck passes wrt signal and fractional lag
- **GIVEN** buffered `float64` tensors of shape `(2, 6, 5)` and a learnable fractional lag tensor `tau = [1.35, 2.70] frames` with `requires_grad=True`
- **WHEN** `torch.autograd.gradcheck` evaluates the delayed readout wrt both the buffered history and `tau`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

### Requirement: Reparameterized Mean-Reverting Stochastic Delay Process
The system SHALL model stochastic subsystem latency as a stationary AR(1) latent process `z_t = (1 - alpha) * mu_z + alpha * z_{t-1} + sigma_z * eps_t` (`0 < alpha < 1`, `sigma_z >= 0`, `eps_t ~ N(0, 1)`) mapped smoothly into `[0, tau_max] frames`. It SHALL preserve pathwise reparameterization gradients wrt `(mu_z, alpha, sigma_z)` and compute exact Gaussian AR(1) KL divergence for variational posteriors `(m_t, s_t)` of shape `(B, T)`.

#### Scenario: Stationary rollout moments match analytical AR(1) mean and autocorrelation
- **GIVEN** `mu_z = 0.2`, `alpha = 0.8`, `sigma_z = 0.3`, and `tau_max = 4.0 frames` rolled out over `T = 5000` steps across `B = 64` sequences
- **WHEN** empirical latent mean, variance, and lag-1 autocorrelation are measured on the second half of the rollout
- **THEN** empirical mean matches `mu_z` within `atol = 0.03`, variance matches `sigma_z**2 / (1 - alpha**2)` within `rtol = 0.08`, and lag-1 autocorrelation matches `alpha` within `atol = 0.04`

#### Scenario: Reparameterized trajectory passes double-precision gradcheck
- **GIVEN** fixed `float64` innovation noise `eps` of shape `(2, 8)` and learnable raw parameters for `(mu_z, alpha, sigma_z)` with `requires_grad=True`
- **WHEN** `torch.autograd.gradcheck` evaluates the `tau` trajectory `(2, 8)` in `frames`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

#### Scenario: Analytical AR(1) KL divergence vanishes at the prior
- **GIVEN** an AR(1) prior with `mu_z = 0.0`, `alpha = 0.5`, `sigma_z = 0.4` and a Gaussian variational trajectory matching the exact conditional mean and variance
- **WHEN** the KL divergence is evaluated
- **THEN** the KL value equals `0.0` within `atol = 1e-7` and is strictly positive when `m_t` or `s_t` is perturbed

### Requirement: First-Order Deformable Mirror Actuator Settling Dynamics
The system SHALL support stateful 1st-order exponential actuator settling `a_t = (1 - beta) * a_{t-1} + beta * u_t` on zonal command tensors `(B, totalAct)` with learnable global scalar or per-actuator `(totalAct,)` settling rate `beta` in `(0, 1]`, mapping settled actuator states `a_t` through the DM influence functions to OPD surfaces `(B, Nres, Nres)` in `m`.

#### Scenario: Unit step command follows analytical exponential rise
- **GIVEN** initial zero actuator state `a_{-1} = 0`, constant command `u_t = 1.0` of shape `(1, totalAct)`, and `beta = 0.4`
- **WHEN** stepped for `t = 0, 1, ..., 6` frames
- **THEN** actuator state `a_t` equals `1.0 - (1.0 - 0.4)**(t + 1)` within `atol = 1e-6` at every frame

#### Scenario: Instantaneous limit reproduces static DM and passes gradcheck
- **GIVEN** a `float64` DM (`Nres = 12`, `Nactuator = 5`) paired with the settling filter
- **WHEN** evaluated at `beta = 1.0` vs. static `dm(u_t)`, and tested at `beta = 0.65` with `torch.autograd.gradcheck` over a 4-step command sequence `(2, 4, totalAct)`
- **THEN** `beta = 1.0` matches `dm(u_t)` in `m` within `atol = 1e-7` and `gradcheck` at `beta = 0.65` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

### Requirement: Epoch-Scheduled Time-Varying DM Physics and Trajectory Evaluation
The system SHALL parameterize `K` piecewise-constant epochs over any selected subset of DM parameters (`rotationAngle` in `deg`, `shiftX`/`shiftY` in `m`, `radialScaling`/`tangentialScaling` in `%`, `anamorphosisAngle` in `deg`, `sign` in `m`, `moffatParameter`, `mechCoupling`, and settling `beta`, globally tied or per-actuator), building `IF` `(totalAct, Nres, Nres)` once per epoch, penalizing inter-epoch jumps, and evaluating $C^1$ cubic trajectories at continuous time `t`.

#### Scenario: Single influence-function build shared across all frames in an epoch
- **GIVEN** an epoch schedule with `K = 3` epochs over `T = 30` frames (`10 frames` per epoch) varying `rotationAngle` (`deg`) and `mechCoupling`
- **WHEN** a 10-frame single-epoch batch `(10, totalAct)` is propagated in training mode
- **THEN** `MakeZonalModes` executes once for that epoch producing a 3D `(totalAct, Nres, Nres)` tensor in `m` per unit command and backpropagates finite gradients only to that epoch's active parameter slot

#### Scenario: Post-fit cubic trajectory matches epoch knots and interpolates smoothly
- **GIVEN** `K = 4` epochs at centers `t = [5.0, 15.0, 25.0, 35.0] s` with monotonically increasing `rotationAngle = [0.0, 1.0, 2.0, 3.0] deg`
- **WHEN** `.at_time(t)` is queried at knot centers and at midpoint `t = 20.0 s`
- **THEN** knot queries match `[0.0, 1.0, 2.0, 3.0] deg` within `atol = 1e-6` and the midpoint equals `1.5 deg` within `atol = 1e-5`

### Requirement: Variational Frame-Series Dynamic Twin Calibration
On unsettled, turbulence-free streams `(commands` `(T, totalAct)`, `frames` `(T, Ndet, Ndet))`, the calibrator SHALL run chunked forward rollouts with Gaussian variational delay posteriors `(m_t, s_t)` `(T,)` and AR(1) KL regularization to jointly fit per-frame delays `tau_hat` (`frames`), `(mu_tau, alpha, sigma_tau)`, settling `beta`, and epoch DM states `theta_{1:K}` without posterior variance collapse (`sigma_tau > 0`).

#### Scenario: Unsettled calibration stream recovers drifting DM geometry and stochastic delay law
- **GIVEN** a synthetic turbulence-free stream (`T = 120 frames`, `K = 2` epochs) generated with DM rotation drifting `0.0 -> 3.0 deg`, `shiftX = 0.04 * D m`, `beta = 0.7`, and AR(1) delay `mu_tau = 1.6 frames`, `sigma_tau = 0.25 frames`
- **WHEN** `fit_stream_variational` optimizes from nominal zero misregistration and `mu_tau = 1.0 frames`
- **THEN** recovered epoch rotations match ground truth within `atol = 0.5 deg`, `mu_tau` matches within `atol = 0.2 frames`, and fitted `sigma_tau` remains strictly positive (`> 0.05 frames`)

### Requirement: Lag-Resolved Probe Demodulation and Online Reconstructor Refresh
Under closed-loop turbulence with white dither probes `p_t` `(B, nProbes)`, the system SHALL accumulate constant-memory lag cross-correlations `H(ell)` of shape `(L_max + 1, nProbes, Ndet, Ndet)` for `ell = 0..L_max frames`, fit epoch DM parameters (with per-probe optical-gain nuisances), `(mu_tau, sigma_tau)`, and `beta`, and rebuild the linear reconstruction matrix `R_k` `(Ndet * Ndet, nModes)` online.

#### Scenario: Streaming lag demodulation recovers fractional lag and DM drift under turbulence
- **GIVEN** a closed-loop turbulent rollout (`Modulation = 3.0 lambda/D`) with known zero-mean modal probes, injected `rotationAngle = 4.0 deg`, and fractional lag `mu_tau = 1.4 frames`
- **WHEN** `ProbeLagAccumulator` streams frames into `H(ell)` (`L_max = 4`) and `fit_lag_demodulated` fits the twin
- **THEN** recovered `rotationAngle` is within `atol = 0.6 deg` of `4.0 deg` and recovered `mu_tau` is within `atol = 0.2 frames` of `1.4 frames`

#### Scenario: Online R(t) refresh outperforms frozen reconstructor under multi-epoch DM drift
- **GIVEN** a multi-epoch closed-loop rollout across which the physical DM drifts to `rotationAngle = 8.0 deg` and `mechCoupling` shifts by `+0.10`
- **WHEN** steady-state residual OPD (`nm` RMS over `wfs.pupil`) with periodic `step_online` + `R_k` refresh is compared against an identical seeded rollout with frozen initial `R_0`
- **THEN** the online-refreshed loop achieves strictly lower steady-state residual `nm` RMS than the frozen-`R_0` loop

### Requirement: Masked-Pupil Gradient Safety, Double-Precision Gradcheck, and Trainer BPTT
All temporal optical paths (`DifferentiableDelayLine`, `MeanRevertingDelay`, `DMSettlingFilter`, `DMEpochSchedule`, `DeformableMirror`, and `WFS`) SHALL preserve `float64`/`complex128` precision and produce finite (`non-NaN`) gradients on masked or partially illuminated pupils. `Trainer` SHALL support opt-in temporal `delay`/`dm_settling` modules and `bptt=True` while keeping default scalar `delay` and `bptt=False` bit-identical.

#### Scenario: Masked-pupil multi-step temporal rollout yields finite gradients and passes gradcheck
- **GIVEN** a `float64` `PyramidWFS` and `DeformableMirror` (`centralObstruction = 0.3` plus a half-pupil zero mask) unrolled for 3 steps through `DifferentiableDelayLine`, `DMSettlingFilter`, and `DMEpochSchedule`
- **WHEN** backpropagated to commands, fractional `tau`, settling `beta`, and active DM parameters, and checked with `torch.autograd.gradcheck` (`useNoise = False`)
- **THEN** every gradient tensor satisfies `torch.isfinite(grad).all()` and `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

#### Scenario: Trainer opt-in BPTT propagates cross-step gradients while defaults stay bit-identical
- **GIVEN** `Trainer` run with `closed_loop_iterations = 3` and identical random seeds
- **WHEN** compared between default `bptt=False` (scalar `delay`) vs. legacy detached behavior, and evaluated with `bptt=True`
- **THEN** `bptt=False` losses are bit-identical (`atol = 0.0`) to detached execution, while `bptt=True` produces finite cross-iteration gradients matching finite-difference loss perturbations within `rtol = 5e-2` in `float64` (noiseless)
