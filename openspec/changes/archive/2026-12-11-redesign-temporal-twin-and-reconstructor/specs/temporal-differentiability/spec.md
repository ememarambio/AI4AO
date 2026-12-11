# Spec Delta

## ADDED Requirements

### Requirement: Continuous-Time Event-Driven ZOH Deformable Mirror Dynamics
The system SHALL advance actuator states `(B, totalAct)` across command arrival timestamps `A_n` (`frames`) via continuous-time Zero-Order-Hold ODE integration with 1st-order rise time `tau_rise >= 0` (`frames`), optional 2nd-order resonance (`omega_0` in `rad/frame`, damping `zeta > 0`), and optional Prony creep terms (`alpha_p`, `tau_p` in `frames`), emitting exposure mean, intra-exposure variance, and `Q`-node states mapped to OPD `(B, Nres, Nres)` in `m`.

#### Scenario: Exact analytical ZOH exposure integration matches continuous ODE quadrature
- **GIVEN** a `float64` actuator command stream `(2, 8, totalAct)` with non-uniform fractional arrival timestamps `A_n` (`frames`), 1st-order `tau_rise = 0.65 frames` plus one Prony creep mode `(alpha_1 = 0.12, tau_1 = 8.0 frames)`, and exposure fraction `d_exp = 1.0 frames`
- **WHEN** analytical `a_exp_mean` and `a_exp_var` are compared against 10,000-point Gauss-Legendre numerical integration of the continuous ZOH ODE on each exposure interval `[k - 1, k]`
- **THEN** both `a_exp_mean` and `a_exp_var` match numerical integration within `atol = 1e-12` and show zero backward pre-echo (`0.0` within `atol = 1e-15`) prior to command arrival

#### Scenario: Second-order underdamped resonance and instantaneous limit pass double-precision gradcheck
- **GIVEN** a `float64` DM (`Nres = 12`, `Nactuator = 5`) driven by the ZOH engine in both the instantaneous limit (`tau_rise = 0.0 frames`, `n_creep = 0`) and 2nd-order underdamped mode (`omega_0 = 2.4 rad/frame`, `zeta = 0.45`) over 4 frames
- **WHEN** the instantaneous limit at integer delay `tau = 1.0 frames` is compared against static `dm(u_{t-1})` in `m`, and `torch.autograd.gradcheck` evaluates the 2nd-order rollout wrt commands, arrival times `A_n`, `omega_0`, and `zeta`
- **THEN** the instantaneous output matches static `dm(u_{t-1})` within `atol = 1e-7 m` and `gradcheck` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

### Requirement: Wavefront Sensor Sub-Exposure Quadrature and Rolling-Shutter Readout
The system SHALL integrate noiseless WFS detector intensities `(B, Ndet, Ndet)` across `Q >= 1` sub-exposure quadrature nodes over exposure fraction `d_exp` in `(0, 1]` `frames` and configurable `global`, `rolling_unidirectional`, or `rolling_dual_half` center-outward rolling-shutter row skews `Delta_tau_roll` (`frames`) before applying detector noise once, paired with differentiable sub-frame atmospheric phase-screen time offsets `delta_t` (`frames`) in `m`.

#### Scenario: Dual-half rolling-shutter skew reproduces center-to-edge actuator step shear
- **GIVEN** a noiseless `PyramidWFS` (`Ndet = 32`, `d_exp = 1.0 frames`) configured with `shutter_mode = "rolling_dual_half"`, `Delta_tau_roll = 0.5 frames`, `Q = 3` quadrature nodes, and a mid-frame ZOH DM step arriving at `A_0 = 0.25 frames`
- **WHEN** the frame-0 detector response change `Delta_I` is measured at center rows (`|y - 15.5| < 2`) versus outer edge rows (`|y - 15.5| > 13`) and differentiated wrt `A_0` and `Delta_tau_roll`
- **THEN** center detector rows exhibit strictly greater step response than edge rows matching analytical row exposure overlap within `rtol = 2e-2`, and all gradients are finite (`non-NaN`)

#### Scenario: Differentiable sub-frame atmospheric wind shift preserves MPS torus state
- **GIVEN** an `InfinitePhaseScreen` (`D = 8.0 m`, `Nres = 64`) stepped via integer subpixel torus state and queried at continuous sub-frame offsets `delta_t = [-0.35, 0.0, +0.35] frames` with learnable wind velocity `(vx, vy)` in `m/s`
- **WHEN** OPD screens `(B, Nres, Nres)` in `m` are evaluated at `delta_t = 0.0` vs. standard stepping and tested with `torch.autograd.gradcheck` in `float64` wrt `delta_t` and `(vx, vy)`
- **THEN** `delta_t = 0.0` matches standard screen output within `atol = 1e-7 m`, advancing sub-frame queries does not mutate persistent `int64` torus counters, and `gradcheck` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

### Requirement: Modal-Space Pseudo-Open-Loop Temporal Reconstructor and Multi-Rate Fusion
The system SHALL map preprocessed WFS signals `(B, Nsignals)` to commands `(B, Nmodes)` via a single spatial projection, modal-space Pseudo-Open-Loop feedback cancellation, and a structured state-space predictor combining damped AR(2) vibration blocks and low-rank cross-modal wind coupling, with optional asynchronous slow-sensor delayed-boxcar fusion over `K_exp` frames at staleness `delta_t` frames and multi-tap matrix export.

#### Scenario: Modal-space POL reconstructor tracks frozen-flow wind and narrowband vibration below static reconstructor error
- **GIVEN** a closed-loop rollout (`delay = 1.6 frames`, `tau_rise = 0.5 frames`) driven by frozen-flow turbulence plus a `45 Hz` tip-tilt vibration (`1000 Hz` loop rate, `0.2827 rad/frame`)
- **WHEN** steady-state pupil residual OPD (`nm` RMS) using the modal-space POL temporal reconstructor is compared against a static linear reconstructor `R_0` with tuned leaky-integrator gain
- **THEN** the temporal reconstructor achieves at least `20%` lower steady-state residual `nm` RMS and its exported multi-tap matrix evaluation matches stateful `forward` outputs within `atol = 1e-6`

#### Scenario: Asynchronous delayed-boxcar slow-sensor fusion corrects low-order drift without staleness oscillation
- **GIVEN** a fast `PyramidWFS` loop (`1000 Hz`) paired with an asynchronous slow `ZernikeWFS` low-order channel integrating over `K_exp = 8` fast frames and arriving with staleness `delta_t = 3 frames`
- **WHEN** `update_slow` fuses the delayed boxcar innovation against the stored `K_exp`-frame state history under a injected `80 nm` RMS low-order NCPA/drift offset
- **THEN** steady-state low-order science residual OPD converges below `15 nm` RMS without closed-loop oscillation

### Requirement: Small-Gain Certified Synthesis and On-Sky Closed-Loop BPTT
The system SHALL synthesize temporal reconstructor parameters under a differentiable Small-Gain H-infinity barrier `max_omega sigma_max(Q(exp(j*omega)) * Delta_G_max(exp(j*omega))) <= gamma_sg < 1` across frequencies `omega` in `[0, pi] rad/frame`, and fine-tune via post-burn-in on-sky closed-loop BPTT minimizing pupil residual OPD variance (`m^2`), intra-exposure variance, and command slew penalty.

#### Scenario: Small-Gain barrier prevents closed-loop POL divergence under plant mismatch
- **GIVEN** a temporal POL reconstructor synthesized on a nominal twin (`tau_rise = 1.1 frames`, optical gain `g = 1.0`) with Small-Gain margin `gamma_sg = 0.80` vs. an unconstrained POL predictor, both deployed on a mismatched sky plant (`tau_rise = 0.2 frames`, optical gain `g = 1.35`)
- **WHEN** rolled out for `200` closed-loop frames
- **THEN** the Small-Gain-constrained reconstructor satisfies `max_omega sigma_max(Q * Delta_G_max) <= 0.80 + 1e-3` and remains bounded with residual RMS strictly below open-loop atmosphere RMS, whereas the unconstrained fit violates the `1.0` gain bound

#### Scenario: On-sky closed-loop BPTT improves post-burn-in science residual OPD without pre-delay zero-grad errors
- **GIVEN** `Trainer.closed_loop_loss` invoked with `bptt = True`, `rollout_mode = "on_sky"`, `closed_loop_iterations = 8`, mean delay `1.6 frames`, and `burn_in = 3`
- **WHEN** gradients are backpropagated over a domain-randomized training step
- **THEN** backpropagation completes without zero-grad errors, all parameter gradients are finite (`non-NaN`), and 20 gradient steps strictly reduce post-burn-in pupil residual OPD `nm` RMS on held-out rollouts

## MODIFIED Requirements

### Requirement: Reparameterized Mean-Reverting Stochastic Delay Process
The system SHALL model stochastic RTC latency `d_t >= tau_min > 0` (`frames`) via a stationary AR(1) latent process `z_t = (1 - alpha)*mu_z + alpha*z_{t-1} + sigma_z*eps_t` (`0 < alpha < 1`, `sigma_z >= 0`) with optional positive stall spikes, enforce CACAO latest-frame-wins arrival preemption `A_t = t + d_t` smoothly gating superseded commands, and compute exact `O(T)` tridiagonal Markov Gaussian KL divergence on `(*B, T)`.

#### Scenario: Stationary rollout moments match analytical AR(1) mean and autocorrelation
- **GIVEN** `tau_min = 0.5 frames`, `tau_max = 4.0 frames`, `mu_z = 0.2`, `alpha = 0.8`, `sigma_z = 0.3` rolled out over `T = 5000` steps across `B = 64` sequences, plus an injected stall test `d_{t-1} = 2.6 frames` followed by `d_t = 0.7 frames`
- **WHEN** empirical latent moments are measured on the second half of the rollout and preemption weights are evaluated on the stall pair
- **THEN** every latency satisfies `d_t >= 0.5 frames`, empirical latent mean matches `mu_z` within `atol = 0.03`, variance matches `sigma_z**2 / (1 - alpha**2)` within `rtol = 0.08`, lag-1 autocorrelation matches `alpha` within `atol = 0.04`, and the overtaken command `t - 1` (`A_{t-1} > A_t`) receives preemption weight `< 0.05` without delaying `A_t`

#### Scenario: Reparameterized trajectory passes double-precision gradcheck
- **GIVEN** fixed `float64` innovation noise `eps` of shape `(2, 8)` and learnable raw parameters for `(mu_z, alpha, sigma_z)` with `requires_grad = True`
- **WHEN** `torch.autograd.gradcheck` evaluates the arrival timestamps `A` (`frames`) and preemption weights `(2, 8)`
- **THEN** `gradcheck` passes within `eps = 1e-6`, `atol = 1e-5`, and `rtol = 1e-4`

#### Scenario: Analytical AR(1) KL divergence vanishes at the prior
- **GIVEN** an AR(1) prior with `mu_z = 0.1`, `alpha = 0.85`, `sigma_z = 0.35` over `T = 32` steps and a tridiagonal Markov Gaussian variational trajectory `(m_t, s_t, r_t)` matching the prior conditional parameters (`m_t = mu_z`, `r_t = alpha`, `s_0 = sigma_z / sqrt(1 - alpha**2)`, `s_{t>=1} = sigma_z`)
- **WHEN** `kl_divergence(m, s, r)` is evaluated and optimized wrt `(m, s, r)`
- **THEN** the KL value equals `0.0` within `atol = 1e-12`, is strictly positive under perturbation, and exhibits zero interior marginal variance collapse (`Var_q(z_t) = sigma_z**2 / (1 - alpha**2)` within `rtol = 1e-10`)

### Requirement: Epoch-Scheduled Time-Varying DM Physics and Trajectory Evaluation
The system SHALL parameterize `K` epochs over selected DM spatial and dynamic parameters (`rotationAngle` and `anamorphosisAngle` in `deg`, `shiftX`/`shiftY` in `m`, `radialScaling`/`tangentialScaling` in `%`, `sign` in `m`, `moffatParameter`, `mechCoupling`, and rise/creep rates in `frames`), building `IF` `(totalAct, Nres, Nres)` in `m` once per epoch, evaluating physical-time $C^1$ Hermite trajectories at time `t` (`s`), and supporting 1st-order tangent IF interpolation.

#### Scenario: Single influence-function build shared across all frames in an epoch
- **GIVEN** an epoch schedule with `K = 3` epochs over `T = 30` frames (`10 frames` per epoch) varying `rotationAngle` (`deg`), `mechCoupling`, and `tau_rise` (`frames`)
- **WHEN** a 10-frame single-epoch batch `(10, totalAct)` is propagated in training mode
- **THEN** `MakeZonalModes` executes once for that epoch producing a 3D `(totalAct, Nres, Nres)` tensor in `m` per unit command and backpropagates finite gradients only to that epoch's active spatial and dynamic slots

#### Scenario: Post-fit cubic trajectory matches epoch knots and interpolates smoothly
- **GIVEN** `K = 4` non-uniform epochs at centers `t = [0.0, 5.0, 25.0, 45.0] s` with linear drift `rotationAngle = [0.0, 0.5, 2.5, 4.5] deg` (as well as uniform `t = [5.0, 15.0, 25.0, 35.0] s` with `[0.0, 1.0, 2.0, 3.0] deg`)
- **WHEN** `.at_time(t)` and its autograd time derivative `d/dt at_time(t)` are queried at knots and across all interior intervals (`t = 2.5, 5.0 - 1e-4, 5.0 + 1e-4, 15.0, 35.0 s`)
- **THEN** `.at_time(t)` reproduces linear ramps identically across all intervals within `atol = 1e-10 deg`, matches all knot values within `atol = 1e-10 deg`, and maintains continuous left/right time derivatives across non-uniform knots within `rtol = 1e-5`

#### Scenario: First-order tangent IF interpolation varies OPD smoothly between epoch centers without per-frame MakeZonalModes
- **GIVEN** a `float64` `DMEpochSchedule` (`K = 2`, `rotationAngle = [0.0, 2.0] deg`) with precomputed epoch influence functions and parameter Jacobians
- **WHEN** `forward_at_time(t, a)` is evaluated across 10 intra-epoch timestamps `t` (`s`) with `requires_grad = True`
- **THEN** `MakeZonalModes` is not invoked during the 10 queries, OPD `(B, Nres, Nres)` in `m` matches exact rebuilt `dm` OPD at midpoint `1.0 deg` within `rtol = 2e-2`, and gradients wrt `t` and `a` are finite

### Requirement: Variational Frame-Series Dynamic Twin Calibration
On turbulence-free streams of commands `(T, totalAct)` and detector frames `(T, Ndet, Ndet)`, the system SHALL optimize tridiagonal Markov Gaussian delay posteriors `(m_t, s_t, r_t)` of shape `(T,)` under calibrated Poisson plus read-out noise variance and exact AR(1) KL regularization via split-graph chunked rollouts, jointly recovering per-frame delays `tau_hat` (`frames`), `(mu_tau, alpha, sigma_tau)`, DM dynamics, and epoch states `theta_{1:K}`.

#### Scenario: Unsettled calibration stream recovers drifting DM geometry and stochastic delay law
- **GIVEN** a synthetic turbulence-free stream (`T = 160 frames`, `K = 2` epochs, `chunk_size = 32`) generated with DM rotation drifting `0.0 -> 3.0 deg`, `shiftX = 0.04 * D m`, `tau_rise = 0.6 frames`, and AR(1) latency `mu_tau = 1.6 frames`, `alpha = 0.80`, `sigma_tau = 0.25 frames`
- **WHEN** `fit_stream_variational` optimizes from nominal zero misregistration and `mu_tau = 1.0 frames`
- **THEN** `MakeZonalModes` executes at most `K = 2` times per outer optimizer step, cross-chunk `tau_rise` gradients match unchunked full-stream backpropagation within `rtol = 1e-5`, recovered rotations match within `atol = 0.4 deg`, `mu_tau` matches within `atol = 0.15 frames`, `alpha` matches within `atol = 0.20`, and `sigma_tau > 0.10 frames`

### Requirement: Lag-Resolved Probe Demodulation and Online Reconstructor Refresh
Under closed-loop turbulence with white dither probes `p_t` `(B, nProbes)`, the system SHALL accumulate lag cross-correlations `H(ell)` `(L_max + 1, nProbes, Ndet, Ndet)` and modal command-probe covariances `G_z(d)` `(L_max + 1, nModes, nProbes)`, support active POL probe cancellation, fit epoch DM states, optical gains, row-skewed delay moments (`frames`), and DM dynamics via SVD-reduced instrumental variables, and refresh the temporal reconstructor online.

#### Scenario: Streaming lag demodulation recovers fractional lag and DM drift under turbulence
- **GIVEN** an 8-mode closed-loop turbulent rollout (`Modulation = 3.0 lambda/D`, `gain = 0.35`) with `nProbes = 4` white modal probes, physical DM `rotationAngle = 8.0 deg`, `tau_rise = 0.7 frames`, `mu_tau = 1.4 frames`, and dual-half rolling-shutter skew `Delta_tau_roll = 0.4 frames`
- **WHEN** `ProbeLagAccumulator` records `H(ell)` and `G_z(d)` (`L_max = 5`) and `fit_lag_demodulated` fits the SVD-reduced closed-loop forward model
- **THEN** recovered `rotationAngle` is within `atol = 0.5 deg`, `mu_tau` is within `atol = 0.15 frames`, `tau_rise` is within `atol = 0.20 frames`, and `LagDemodFitResult` reports distinct `sigma_z_marginal` and `sigma_z_innov` fields

#### Scenario: Online R(t) refresh outperforms frozen reconstructor under multi-epoch DM drift
- **GIVEN** a multi-epoch closed-loop turbulent rollout (`delay = 1.6 frames`, `tau_rise = 0.6 frames`) across which physical DM `rotationAngle` drifts to `8.0 deg` and `mechCoupling` shifts by `+0.10`
- **WHEN** steady-state residual OPD (`nm` RMS over `wfs.pupil`) under periodic `step_online` temporal POL reconstructor refresh is compared against identical seeded rollouts with frozen initial `R_0` and static spatial-only `R_k`
- **THEN** the `step_online` temporal-reconstructor loop achieves strictly lower steady-state residual `nm` RMS than both the frozen-`R_0` loop and the static-`R_k` loop

### Requirement: Masked-Pupil Gradient Safety, Double-Precision Gradcheck, and Trainer BPTT
All temporal optical, calibration, and spectral paths SHALL execute natively in `float32`/`complex64` on CPU, CUDA, and MPS without on-device `float64` casts while preserving exact `float64`/`complex128` precision on CPU/CUDA and finite (`non-NaN`) gradients on masked pupils. Closed-loop training SHALL synchronize stochastic latency draws across parallel runs, isolate frozen twin gradients, and keep default scalar `delay` with `bptt=False` bit-identical.

#### Scenario: Masked-pupil multi-step temporal rollout yields finite gradients and passes gradcheck
- **GIVEN** a `float64` `PyramidWFS` (`shutter_mode = "rolling_dual_half"`, `Q = 2`) and `DeformableMirror` (`centralObstruction = 0.3` plus a half-pupil zero mask) unrolled for 3 steps through `DropStaleRTCDelay`, `MarkovZOHActuatorEngine`, and `DMEpochSchedule`
- **WHEN** backpropagated to commands, arrival times, `tau_rise`, and active DM parameters, and checked with `torch.autograd.gradcheck` (`useNoise = False`)
- **THEN** every gradient tensor satisfies `torch.isfinite(grad).all()` and `gradcheck` passes within `eps = 1e-6`, `atol = 1e-4`, and `rtol = 1e-3`

#### Scenario: Trainer opt-in BPTT propagates cross-step gradients while defaults stay bit-identical
- **GIVEN** `Trainer` run with identical random seeds across `bptt = False` (scalar `delay`) vs. legacy detached execution, and evaluated with `bptt = True`, `rollout_mode = "on_sky"`, `closed_loop_iterations = 6`, and `train_many` running two models in parallel with stochastic `DropStaleRTCDelay` and frozen `MarkovZOHActuatorEngine`
- **WHEN** losses, gradients, and device dtype allocations (`float32` on `mps`/guard tests, `float64` finite-difference checks on CPU) are compared
- **THEN** `bptt = False` losses are bit-identical (`atol = 0.0`) to detached execution, parallel runs share identical sampled latency trajectories, frozen twin parameters retain `.grad is None`, `float32` runs allocate zero on-device `float64` tensors, and `bptt = True` cross-iteration gradients match `float64` finite differences within `rtol = 5e-2`

## REMOVED Requirements

### Requirement: Differentiable Fractional Subsystem Delay Line
**Reason**: Discrete 4-tap Catmull-Rom command interpolation introduces non-physical `-7.2%` anti-causal pre-echoes before hardware command arrival and decouples DAC arrival timestamps from continuous-time DM settling and camera exposure integration.
**Migration**: Pass command tensors and continuous arrival timestamps `A_n` from `DropStaleRTCDelay` (or deterministic `n + tau`) directly into `MarkovZOHActuatorEngine`.

### Requirement: First-Order Deformable Mirror Actuator Settling Dynamics
**Reason**: Frame-locked discrete settling `a_t = (1 - beta) * a_{t-1} + beta * u_t` ignores intra-frame command switching offsets, camera exposure smearing, 2nd-order membrane resonance, and viscoelastic elastomer creep, and exhibits a derivative kink and log-rate singularity at `beta -> 1`.
**Migration**: Use `MarkovZOHActuatorEngine` with `tau_rise >= 0` (`tau_rise = 0` for instantaneous response), optional `order = 2` (`omega_0`, `zeta`), and optional `n_creep >= 1` Prony creep modes.
