# Design

## Context

See `proposal.md` for motivation and `specs/temporal-differentiability/spec.md` for normative behavior contracts.

Four repository constraints govern this design:
1. **Apple Silicon (`mps`) + `float64` `gradcheck` duality**: After merging `feat/mps-compatibility` (`d20e30d`), `AI4AO` supports `"mps"` via `default_device()`, `InfinitePhaseScreen` accumulates persistent frozen-flow displacements in `int64` subpixel quanta (`_SUBPIXEL = 1 << 36` quanta/px), and `Trainer` / `Utils` avoid on-device `float64` allocations on Metal. Because PyTorch's MPS backend rejects `torch.float64` and `torch.complex128` tensors on-device while `AGENTS.md` mandates `torch.autograd.gradcheck` in `float64`/`complex128`, every temporal, optical, calibration, and spectral operator must derive all working dtypes dynamically from its inputs/buffers (`float32`/`complex64` on `mps`; `float64`/`complex128` on `cpu`/`cuda`).
2. **Sensor-agnostic optical backbone (`TorchPropagator.WFS`, no `shwfs` dependency)**: On this branch, active wavefront sensors are `PyramidWFS`, `FocalPlaneWFS`, and `ZernikeWFS`, all sharing `TorchPropagator.WFS`'s batched `torch.fft` (`P0 -> F1 -> P2 -> F3`, zero frequency at index `N // 2` via `fftshift`/`ifftshift`) and `FramePreprocess.ProcessFrame` (which preserves smooth gradients on masked or unilluminated subapertures/pixels via detached/positive flux normalization clamps without `0/0` divisions). Sub-exposure quadrature, rolling-shutter readout blending, calibration, and temporal reconstruction must operate cleanly on `(B, Ndet, Ndet)` detector intensities and `(B, Nsignals)` preprocessed signals so `ShackHartmannWFS` inherits them automatically later.
3. **Stateless spatial `DeformableMirror` contract**: `DeformableMirror.forward(coefs)` remains a stateless spatial contraction `einsum(..., IF)`. All temporal ODE state, arrival queues, and epoch schedules stay encapsulated in `AI4AO/Temporal.py`.
4. **CACAO RTC memory-bandwidth & stability bounds**: High-order adaptive optics systems (scaling toward Subaru AO3k's 3,228-actuator ALPAO voice-coil membrane DM and CACAO GPU RTC) require sub-`200 us` per-tick inference (ruling out multi-tap dense sensor-space matrix stacks) and certified closed-loop stability under inevitable sky/twin optical-gain and settling mismatches.

## Goals / Non-Goals

**Goals:**
- Exact $O(1)$-state continuous-time Zero-Order-Hold (ZOH) actuator physics (`MarkovZOHActuatorEngine`) with 1st/2nd-order rise/resonance and Prony viscoelastic creep, paired with CACAO latest-frame-wins arrival timing (`DropStaleRTCDelay`).
- Batched sub-exposure $Q$-node quadrature and sCMOS detector-row rolling-shutter blending in `TorchPropagator.WFS` paired with non-mutating sub-frame continuous wind/time Fourier shifts in `InfinitePhaseScreen`.
- Statistically consistent variational (Path A) and closed-loop instrumental-variables (Path B) dynamic twin calibration in `DynamicTwinCalibrator`.
- A CACAO-exportable, Small-Gain $\mathcal{H}_\infty$-certified `TemporalPOLReconstructor` supporting asynchronous multi-rate slow-sensor delayed-boxcar fusion, Stage 1 discrete-equivalent spectral synthesis, Stage 2 `Trainer` `rollout_mode="on_sky"` BPTT, and online refresh via `DynamicTwinCalibrator.step_online`.

**Non-Goals:**
- Merging or modifying `ShackHartmannWFS`, multi-LGS asterism ray-tracing, off-axis LTAO cone compression $\gamma_l(t) = 1 - h_l / H_{\text{Na}}(t)$, or sodium plume elongation kernels (deferred to the `shwfs` / ULTIMATE-START integration change).
- FIFO backlog queueing (`LindleyQueueDelay`) or nonlinear ferroelectric piezo hysteresis loops (CACAO uses latest-frame-wins ring buffers and ALPAO voice-coil elastomer DMs exhibit `<1%` magnetic hysteresis).

## Decisions

### 1. Baseline Merge of `feat/mps-compatibility` & Strict Dtype Preservation

```text
  main ---> feat/mps-compatibility ---+
                                      +--> merged baseline ---> redesign-temporal-twin-and-reconstructor
  main ---> feat/temporal-diff -------+
```

- **Approach**: Merge `feat/mps-compatibility` into `feat/temporal-differentiability` first, resolving overlapping edits in `AI4AO/TorchPropagator.py`, `AI4AO/Trainer.py`, and `AI4AO/__init__.py` by retaining both `feat/mps-compatibility`'s MPS sync/metric/AreaResample paths and `feat/temporal-differentiability`'s dynamic `self._float_dtype` / `self._complex_dtype` propagation (replacing any hardcoded `torch.float32` / `torch.complex64` in `TorchPropagator.py` and `PSD.py` with input-derived dtypes, and moving any CPU scalar `float64` reductions behind `.detach().cpu().double()`).
- *Rationale*: Guarantees zero MPS `TypeError: Cannot convert a MPS Tensor to float64` crashes while keeping every optical and temporal path `gradcheck`-clean in `float64`/`complex128` on CPU.
- *Alternatives considered*: Wrapping MPS calls in automatic `float32` downcasts inside `forward` (rejected: silently corrupts precision if a CPU/CUDA caller explicitly requests `float64`).

### 2. Continuous-Time Event-Driven `MarkovZOHActuatorEngine` (Retiring `DifferentiableDelayLine` & `DMSettlingFilter`)

A physical DAC holds piecewise-constant command $u(t) = u_n$ on $[A_n, A_{n+1})$ (weighted by preemption gate $g_n \in (0, 1]$ when frame drops occur; see Decision 3). By the Markov property of linear time-invariant ODEs, carrying the continuous boundary state $\mathbf{x}(t_{k-1})$ at frame boundary $t_{k-1} = k - 1$ summarizes the entire past $\{A_n \le t_{k-1}\}$ in **$O(1)$ memory**, requiring integration only across the $0, 1,$ or $2$ pending arrival events in $(t_{k-1}, t_k]$:

- **Fast Mode + Prony Viscoelastic Creep**:
  - **1st-order fast mode (`order=1`, default)**: $\tau_{\text{rise}}\,\dot{a}_{\text{fast}}(t) + a_{\text{fast}}(t) = u(t)$, parameterized via $\tau_{\text{rise}} = \tau_{\text{rise,min}} + \operatorname{softplus}(\tilde{\tau}_{\text{rise}})$ (or exact `instantaneous=True` / $\tau_{\text{rise}} = 0 \implies a_{\text{fast}}(t) = u(t)$). On any constant-command sub-interval $[t_a, t_b]$ of duration $\Delta = t_b - t_a > 0$ with held command $\bar{u}$:
    $$a_{\text{fast}}(t_b) = e^{-\Delta/\tau_{\text{rise}}} a_{\text{fast}}(t_a) + \big(1 - e^{-\Delta/\tau_{\text{rise}}}\big)\bar{u},$$
    $$\int_{t_a}^{t_b} a_{\text{fast}}(t)\,dt = \bar{u}\Delta + \tau_{\text{rise}}\big(1 - e^{-\Delta/\tau_{\text{rise}}}\big)\big(a_{\text{fast}}(t_a) - \bar{u}\big),$$
    evaluated with Taylor-safe $\operatorname{expm1}(-\Delta/\tau_{\text{rise}})$ expansions as $\Delta/\tau_{\text{rise}} \to 0$ so gradients wrt $A_n$ and $\tau_{\text{rise}}$ remain smooth and overflow-free everywhere.
  - **2nd-order membrane resonance (`order=2`)**: $\ddot{a}_{\text{fast}} + 2\zeta\omega_0\dot{a}_{\text{fast}} + \omega_0^2 a_{\text{fast}} = \omega_0^2 u(t)$ ($\omega_0 > 0$ in `rad/frame`, $\zeta > 0$), advanced via the exact $2\times 2$ state-transition matrix $\Phi(\Delta) = \exp(F\Delta)$ and closed-form first/second moment integrals across underdamped ($\zeta < 1$), critically damped, and overdamped regimes (using smooth complex/hyperbolic sinc series near $\zeta = 1$).
  - **Prony elastomer creep (`n_creep = P >= 0`)**: $P$ decoupled slow exponential modes $\tau_p \dot{c}_p + c_p = u(t)$ ($\tau_p > \tau_{\text{rise}}$, $\alpha_p \ge 0$), forming total effective surface displacement $a_{\text{eff}}(t) = a_{\text{fast}}(t) + \sum_{p=1}^P \alpha_p c_p(t)$ (normalized or additive per configuration).
- **Triple Exposure Output**:
  Over exposure window $\mathcal{W}_k = [t_k - d_{\text{exp}} - \Delta\tau_{\text{offset}},\, t_k - \Delta\tau_{\text{offset}}]$ ($d_{\text{exp}} \in (0, 1]$):
  1. `a_exp_mean`: analytical exposure average $\bar{a}_k = \frac{1}{d_{\text{exp}}}\int_{\mathcal{W}_k} a_{\text{eff}}(t)\,dt$,
  2. `a_exp_var`: analytical intra-exposure variance $\sigma_{\text{intra}, k}^2 = \frac{1}{d_{\text{exp}}}\int_{\mathcal{W}_k} \big(a_{\text{eff}}(t) - \bar{a}_k\big)^2 dt$ (closed-form piecewise quadratic exponential integral for $Q = 1$ Strehl/loss damping),
  3. `a_nodes`: exact instantaneous $a_{\text{eff}}(t_{k,q})$ evaluated at $Q$ sub-exposure quadrature timestamps $t_{k,q}$ when `TorchPropagator.WFS` runs multi-node optical blur / rolling-shutter blending.
- *Rationale*: Eliminates Catmull-Rom's `-7.2%` anti-causal pre-ringing, eliminates the `29.4%` fractional-boundary error of discrete-decayed FIFO hybrids, avoids the $\beta \to 1$ log-rate singularity, and achieves `~1e-16` `float64` precision in $O(1)$ recurrent state.
- *Alternatives considered*: Keeping `DifferentiableDelayLine` + `DMSettlingFilter` in parallel (rejected per user architectural decision: clean replacement eliminates duplicate temporal pathways and broken discrete approximations).

### 3. Causal CACAO `DropStaleRTCDelay` & Tridiagonal Markov Gaussian AR(1) KL

- **Arrival & Preemption Model**:
  - Latent AR(1) trajectory $z_0 = \mu_z + \frac{\sigma_z}{\sqrt{1-\alpha^2}}\epsilon_0$, $z_n = (1-\alpha)\mu_z + \alpha z_{n-1} + \sigma_z \epsilon_n$ (vectorized via lower-triangular / parallel scan for trajectory sampling) maps to bounded processing latency above a hard hardware dead-time floor $\tau_{\min} > 0$:
    $$d_n = \tau_{\min} + (\tau_{\max} - \tau_{\min})\operatorname{sigmoid}(z_n) + j_n^{\text{stall}}, \qquad A_n = n + d_n,$$
    where $j_n^{\text{stall}} \ge 0$ optionally injects sporadic heavy-tailed OS/DMA stalls during forward simulation and domain-randomized training.
  - **CACAO Latest-Frame-Wins Preemption**: In CACAO shared-memory streams, if an older command $m < n$ finishes after a newer command $n$ ($A_m \ge A_n$), the newer write preempts the stale frame without queueing a FIFO backlog. Differentiably, command $m$'s effective switching weight against subsequent arrivals $n \in \{m+1, \dots, \min(m + W_{\text{preempt}}, T-1)\}$ is gated by:
    $$g_m = \prod_{n > m} \operatorname{sigmoid}\!\big(\eta\,(A_n - A_m)\big),$$
    so when $A_m < A_n$ (normal causal order, $\eta \approx 20\text{--}50$), $g_m \approx 1$; when $A_m > A_n$ (stalled frame overtaken), $g_m \to 0$, smoothly suppressing command $m$'s transition in `MarkovZOHActuatorEngine` so the DM holds its prior command until $A_n$ arrives.
- **Exact $O(T)$ Tridiagonal Markov Gaussian Variational KL**:
  - Parameterize the variational posterior over $z_{0:T-1}$ as a non-stationary 1st-order Markov Gaussian chain:
    $$z_0 = m_0 + s_0 \xi_0, \qquad z_t = m_t + r_t(z_{t-1} - m_{t-1}) + s_t \xi_t \quad (t = 1, \dots, T-1), \qquad \xi_t \sim \mathcal{N}(0, 1),$$
    with $s_t = \operatorname{softplus}(\tilde{s}_t) + \epsilon_\sigma$ and $r_t = \tanh(\tilde{r}_t) \in (-1, 1)$ ($3T - 1$ scalars).
  -Marginal variances propagate in $O(T)$ via $v_0^{(q)} = s_0^2$, $v_t^{(q)} = r_t^2 v_{t-1}^{(q)} + s_t^2$, with lag-1 covariance $\operatorname{Cov}_q(z_t, z_{t-1}) = r_t v_{t-1}^{(q)}$. By the chain rule of KL divergence for Markov chains $\operatorname{KL}(q \| p) = \operatorname{KL}(q(z_0)\|p(z_0)) + \sum_{t=1}^{T-1}\mathbb{E}_{q(z_{t-1})}\!\left[\operatorname{KL}\big(q(z_t|z_{t-1}) \,\|\, p(z_t|z_{t-1})\big)\right]$:
    $$\operatorname{KL}(q_{\text{Markov}} \,\|\, p_{\text{AR(1)}}) = \frac{1}{2}\!\left[\log\frac{v_0}{s_0^2} + \frac{s_0^2 + (m_0 - \mu_z)^2}{v_0} - 1\right] + \frac{1}{2}\sum_{t=1}^{T-1}\!\left[\log\frac{\sigma_z^2}{s_t^2} + \frac{s_t^2 + (r_t - \alpha)^2 v_{t-1}^{(q)} + \big(m_t - \mu_z - \alpha(m_{t-1} - \mu_z)\big)^2}{\sigma_z^2} - 1\right],$$
    where $v_0 = \sigma_z^2 / (1 - \alpha^2)$. At $m_t = \mu_z, r_t = \alpha, s_0 = \sqrt{v_0}, s_{t\ge 1} = \sigma_z$, $\operatorname{KL} \equiv 0$ identically with $v_t^{(q)} \equiv v_0$ (zero variance collapse and zero downward $\hat{\alpha}$ bias).
- *Alternatives considered*: Mean-field diagonal Gaussian $q$ (`r_t = 0`, rejected: causes $(1+\alpha^2)/(1-\alpha^2) = 6.21\times$ interior variance collapse at $\alpha = 0.85$); dense $T\times T$ Cholesky $q$ (rejected: $O(T^2)$ parameters and $O(T^3)$ compute for zero gain over an AR(1) prior whose precision matrix is strictly tridiagonal).

### 4. Physical-Time Non-Uniform $C^1$ Hermite `DMEpochSchedule` & Tangent IF Interpolation

- **Phantom-Knot Uniform `catmull_rom_interp`**: Extrapolate linear phantom boundary samples $x_{-1} = 2x_0 - x_1$ and $x_L = 2x_{L-1} - x_{L-2}$ instead of clamping indices to `0` and `L - 1`, restoring exact reproduction of linear ramps $x_k = a k + b$ across the entire domain $[0, L-1]$.
- **Physical-Time Cubic Hermite `.at_time(t)`**: On epoch centers $t_0 < t_1 < \dots < t_{K-1}$ with intervals $h_j = t_{j+1} - t_j$ and secant slopes $\Delta_j = (\theta_{j+1} - \theta_j)/h_j$, compute interior physical-time tangents
  $$m_j = \frac{h_j \Delta_{j-1} + h_{j-1}\Delta_j}{h_{j-1} + h_j} \quad (1 \le j \le K-2), \qquad m_0 = \Delta_0,\quad m_{K-1} = \Delta_{K-2}$$
  (for $K \ge 3$, or standard 3-point one-sided end slopes when unconstrained; linear interpolation for $K = 2$), and evaluate the cubic Hermite basis in $s = (t - t_j)/h_j$ scaling tangents by $h_j m_j$ and $h_j m_{j+1}$. Because $\frac{d}{dt} = \frac{1}{h_j}\frac{d}{ds}$, $\left.\frac{d\theta}{dt}\right|_{t_j^-} = m_j = \left.\frac{d\theta}{dt}\right|_{t_j^+}$ holds **identically** on arbitrary non-uniform `epoch_times`, and any linear drift $\theta(t) = a t + b$ yields $\Delta_j \equiv a \implies m_j \equiv a \implies \hat{\theta}(t) \equiv a t + b$ to machine precision.
- **Active Dynamic Slots & Tangent IF**: Include `"tau_rise"` (and optional creep amplitudes/times) in `DMEpochSchedule` alongside spatial DM parameters, and provide `cache_epoch_tangents()` + `forward_at_time(t, a)` computing first-order directional derivatives $\partial IF_k / \partial \theta_p$ via forward/reverse autograd once per epoch so intra-epoch rollouts evaluate smooth $IF(t) \approx IF_k + \sum_p (\theta_p(t) - \theta_{p,k})\frac{\partial IF_k}{\partial \theta_p}$ without calling `MakeZonalModes()` per frame.

### 5. Sub-Exposure $Q$-Node Quadrature, sCMOS Rolling-Shutter Blending & MPS-Safe Sub-Frame Atmosphere

```text
  Frame k window: [t_k - d_exp - Delta_tau_roll,  t_k]
    Sub-exposure optical nodes t_{k,1} < t_{k,2} < ... < t_{k,M}:
      opd(t_{k,m}) = opd_atmos(t_{k,m}) - dm(a_nodes(t_{k,m}))
             |
             v  batched WFS FFT (M*B, Nres, Nres) -> noiseless I(t_{k,m}) (M, B, H_det, W_det)
             v  row-dependent quadrature weights W_row(y_det, m)  [sum_m W_row = 1]
      I_rolling(b, y, x) = sum_m W_row(y, m) * I(t_{k,m})[m, b, y, x]
             |
             v  single-pass WFS.AddNoise(I_rolling) -> FramePreprocess.ProcessFrame
```

- **Batched Vectorized Optical Propagation & FFT Conventions (`TorchPropagator.WFS`)**:
  - When `Q == 1` and `shutter_mode == "global"` (default), `WFS.forward(opd, pupil)` executes its single-pass `P0 -> F1 -> P2 -> F3` pipeline untouched (zero overhead, bit-identical).
  - When sub-exposure integration is enabled (`Q > 1` or `shutter_mode != "global"` with `Delta_tau_roll > 0`), `WFS.forward_subexposures(opd_nodes, pupil, node_offsets)` reshapes `opd_nodes` `(M, B, Nres, Nres)` into `(M * B, Nres, Nres)`, runs a **single vectorized batched `torch.fft` optical pass** preserving `AI4AO`'s centered `fftshift`/`ifftshift` (`N // 2`) convention and masked-pupil zero-amplitude padding (`pupil * exp(j * 2*pi/lambda * opd)` produces zero electric field outside `pupil`, avoiding phase singularities), obtains noiseless detector intensities `I_nodes` `(M, B, H_det, W_det)`, contracts against smooth differentiable row-overlap quadrature weights `W_row` `(H_det, M)` ($\sum_m W_{\text{row}}(y, m) = 1$, $W_{\text{row}} \ge 0$), and applies `self.AddNoise(I_integrated)` **once**.
  - Row-skew profiles $\Delta\tau_{\text{row}}(y) \in [0, \Delta\tau_{\text{roll}}]$ for row index $y \in \{0, \dots, H_{\text{det}}-1\}$:
    - `"global"`: $\Delta\tau_{\text{row}}(y) = 0$,
    - `"rolling_unidirectional"`: $\Delta\tau_{\text{row}}(y) = \Delta\tau_{\text{roll}}\,\frac{H_{\text{det}} - 1 - y}{\max(H_{\text{det}} - 1, 1)}$ (top rows expose earliest, bottom row finishes at $t_k$),
    - `"rolling_dual_half"` (Hamamatsu ORCA sCMOS center-split): $\Delta\tau_{\text{row}}(y) = \Delta\tau_{\text{roll}}\!\left(1 - \frac{|y - \frac{H_{\text{det}}-1}{2}|}{\max(\frac{H_{\text{det}}-1}{2}, 1/2)}\right)$ (center rows expose/read earliest at lag $\Delta\tau_{\text{roll}}$, top/bottom edges finish at $t_k$, or reversed via `rolling_direction="edge_to_center"`).
  - Downstream `FramePreprocess.ProcessFrame` normalizes flux with clamped positive denominators (`clamp_min`), preserving finite (`non-NaN`) gradients on masked or unilluminated subapertures/pixels.
- **MPS-Safe Differentiable Sub-Frame `InfinitePhaseScreen.at_offset(delta_t, wind=None)`**:
  - Keep `feat/mps-compatibility`'s persistent `int64` subpixel displacement `self.s` (`_SUBPIXEL = 1 << 36`) completely detached and unmutated during sub-frame queries.
  - To evaluate OPD at continuous frame offset $\delta t$ (`float32` on `mps`, `float64` on `cpu` `gradcheck`), convert the base `int64` modulo-reduced torus coordinates to working float dtype and add the differentiable continuous displacement $\delta\mathbf{s}_l = \mathbf{v}_l\,(\delta t / f_{\text{loop}})$ (in `m`) directly inside the separable 1D Fourier phase-ramp exponentials $\exp(2\pi i f_x (s_{l,x} + \delta s_{l,x}))$ on level 0 (`fft2`) and coarse subharmonic matrices (`coarseET`). At $\delta t = 0$, output matches standard screen evaluation while keeping `gradcheck` exact wrt $\delta t$ and $\mathbf{v}_l$.

### 6. Unbiased Calibration in `DynamicTwinCalibrator`

- **Path A (`fit_stream_variational`) — Split-Graph Adjoint Chunking & Noise-Calibrated ELBO**:
  1. **Outer 1D + IF Graph (built once per Adam step)**: Sample $(z_{0:T-1}, A_{0:T-1}, g_{0:T-1})$ from the tridiagonal Markov variational posterior `(m, s, r)`, run `MarkovZOHActuatorEngine` over the full `T`-frame command stream in $O(T \cdot N_{\text{act}})$ memory to obtain `a_all` `(T, ...)` without detaching state across chunk boundaries, and build `IF_0..IF_{K-1}` **once** (`K` calls to `MakeZonalModes()`, down from $\lceil T / L_c \rceil$).
  2. **Chunked Detached Optical Adjoint Accumulation**: Slice `L_c`-frame chunks, detach leaf tensors `a_leaf = a_all[start:end].detach().requires_grad_(True)` and `IF_leaf = IF_k.detach().requires_grad_(True)`, propagate through `self.wfs`, evaluate the **calibrated Poisson-Gaussian negative log-likelihood**
     $$\mathcal{L}_{\text{NLL}, t} = \frac{1}{2}\sum_{y,x}\left[\frac{\big(\hat{I}_t(y,x) - I_t^{\text{obs}}(y,x)\big)^2}{\hat{\sigma}_{t}^2(y,x)} + \log \hat{\sigma}_{t}^2(y,x)\right], \qquad \hat{\sigma}_t^2 = \frac{\max(\hat{I}_t, \epsilon_I)}{N_{\text{phot}}} + \left(\frac{\sigma_{\text{RON}}}{N_{\text{phot}}}\right)^2$$
     (falling back to homoscedastic detached pixel variance $\hat{\sigma}_{\text{emp}}^2$ when `n_photons` is unspecified), call `.backward()` on the detached chunk to collect `a_leaf.grad` and accumulate `IF_grads[k] += IF_leaf.grad`, freeing WFS FFT activations immediately.
  3. **Single Outer Backward Pass**: Contract `(a_all * a_grads).sum() + sum_k (IF_k * IF_grads[k]).sum() + kl_divergence(m, s, r)` in one `.backward()`, delivering **bit-exact full-stream temporal and spatial gradients** in $O(L_c N_{\text{res}}^2)$ peak VRAM.
- **Path B (`ProbeLagAccumulator` + `fit_lag_demodulated`) — Full-Modal SVD-Reduced IV & Active POL Probe Cancellation**:
  1. **Active RTC POL Probe Cancellation**: Helper `cancel_probe_pol(frames_or_signals, a_probe_eff, D_probe)` subtracts the twin-predicted probe WFS signature before the closed-loop controller sees the measurement, minimizing closed-loop probe feedback and preserving on-sky Strehl during calibration.
  2. **Exact Closed-Loop Modal Cross-Covariance (`0.00%` Rotation Tail Bias)**: Alongside $H_{\text{obs}}(\ell) = \frac{\text{sign}}{W_\ell}\sum_t (I_t - \bar{I}_\ell) p_{t-\ell}^\top \Sigma_p^{-1} \in \mathbb{R}^{(L_{\max}+1)\times N_p \times H_{\text{det}} \times W_{\text{det}}}$, `ProbeLagAccumulator.update(..., modal_commands=z_ctrl_t)` accumulates $G_z(d) = \frac{1}{W_d}\sum_t z_{\text{ctrl}, t} p_{t-d}^\top \Sigma_p^{-1} \in \mathbb{R}^{(L_{\max}+1)\times N_{\text{modes}}\times N_p}$ (`< 50 KB`). Total effective actuator impulse response at lag $d$ is $G_c(d) = \delta_{d,0} P + M_{2C} G_z(d) \in \mathbb{R}^{N_{\text{act}}\times N_p}$.
  3. **SVD Spatial Basis Compression + Row-Resolved Rolling-Shutter Kernel**: Factor the stacked spatial command matrix $[G_c(0), \dots, G_c(L_{\max})] \approx U_r S_r V_r^\top$ via truncated SVD (`r <= min(totalAct, 2 * N_p)`), evaluate `wfs.BuildInteractionMatrix` on only those $r$ basis modes `einsum('rc,cwh->rwh', U_r.T, IF_0)` (`r << totalAct`), reconstruct $D_c(d)(y, x)$, and convolve with the row-dependent expected ZOH + rolling-shutter lag kernel $\bar{h}(m, y)$ of shape `(L_max + 1, H_det, 1)`:
     $$H_{\text{pred}}(\ell, p, y, x) = \sum_{m=0}^{\ell} \bar{h}(m, y)\, D_{c}(\ell - m)[p, y, x].$$
  4. **Explicit Latent Variance Fields**: `LagDemodFitResult` exposes both `sigma_z_marginal` ($\sqrt{v_0}$, directly identifiable from marginal lag spreading) and `sigma_z_innov = sigma_z_marginal * sqrt(1 - alpha_assumed**2)` (matching `DropStaleRTCDelay`'s innovation parameter).

### 7. `TemporalPOLReconstructor` & Multi-Rate Delayed-Boxcar Slow-Sensor Fusion

```text
  Fast WFS signal s_t (B, N_s)
       |
       v  [1x Fast MVM: R_spatial(t) in R^{N_m x N_s}]
  dx_t^CL (B, N_m)  +  G_modal(t) * a_eff_hat(u_{t-D:t-1})  --->  z_t^POL (B, N_m)
                                                                       |
       +---------------------------------------------------------------+
       v
  [Structured Modal SSM]
    x_{t|t-1} = A_struct * x_{t-1|t-1}        (A_struct = diag_boil/AR(2)_vib + U * Lambda * V^T)
    x_{t|t}   = x_{t|t-1} + K_fast * (z_t^POL - C_fast * x_{t|t-1})
    (Optional async slow WFS: update_slow against boxcar 1/K_exp * sum_{j=d}^{d+K_exp-1} C_slow * x_{t-j})
       |
       v  [Lead Projection & DM Pre-Emphasis]
  u_t = P_DM_lead(tau_hat, tau_rise_hat) * C_lead * x_{t|t}   (direct_command = True)
```

- **State-Space Structure (`AI4AO/Temporal.py:TemporalPOLReconstructor`)**:
  - Sets `direct_command = True` and exposes `.reset(batch_size=...)` and `.detach_state()`.
  - **Spatial front-end**: `s_t = signal.flatten(start_dim=1)` $\to \delta\hat{z}_t^{\text{CL}} = s_t R_{\text{spatial}}^\top$ (`(B, N_modes)`).
  - **Compact Modal POL**: Tracks past dispatched commands $u$ through an internal shadow `MarkovZOHActuatorEngine` (configured with calibrated $\hat{\tau}, \hat{\tau}_{\text{rise}}, \hat{\omega}_0, \hat{\zeta}$, creep, and mean row-skew weight) producing $\hat{a}_{\text{eff}, t} \in \mathbb{R}^{B \times N_{\text{modes}}}$, and forms $\hat{z}_t^{\text{POL}} = \delta\hat{z}_t^{\text{CL}} + \hat{a}_{\text{eff}, t} G_{\text{modal}}^\top$, where $G_{\text{modal}} = R_{\text{spatial}} \hat{D}_{\text{modal}} \in \mathbb{R}^{N_{\text{modes}} \times N_{\text{modes}}}$ ($\approx I$ at nominal calibration, tracking optical-gain and misregistration shifts cleanly in $O(N_{\text{modes}}^2)$ rather than $O(N_s N_{\text{act}})$).
  - **Physics-Factored State Transition $A_{\text{struct}}$**: Operates on state $\mathbf{x}_t \in \mathbb{R}^{B \times N_x}$ ($N_x = N_{\text{modes}} + 2 N_{\text{vib}}$), combining:
    1. Per-mode boiling decay $\operatorname{diag}(\boldsymbol{\rho})$ ($\rho_i \in (0, 1)$),
    2. Low-rank cross-modal wind advection $U \operatorname{diag}(\boldsymbol{\lambda}) V^\top$ ($\text{rank } r \ll N_{\text{modes}}$, constrained so $\|A_{\text{atm}}\|_2 < 1$),
    3. $N_{\text{vib}}$ damped $2\times 2$ rotation-oscillator blocks $r_{\text{vib}, j}\begin{bmatrix}\cos\omega_j & -\sin\omega_j \\ \sin\omega_j & \cos\omega_j\end{bmatrix}$ ($r_{\text{vib}, j} \in (0, 1)$, $\omega_j \in (0, \pi)$ `rad/frame`) capturing narrowband telescope/spider vibrations.
  - **Asynchronous Slow-Sensor Delayed-Boxcar Fusion (`update_slow`)**: Maintains a short ring buffer of recent modal states $\mathbf{x}_{t - H_{\text{slow}} : t}$. When a slow truth/low-order sensor (e.g., `ZernikeWFS` or `FocalPlaneWFS`) finishes a $K_{\text{exp}}$-frame integration and arrives with transport staleness $\delta_t$ frames, `update_slow(s_slow, boxcar_steps=K_exp, staleness=delta_t)` computes the exact delayed boxcar prediction $\hat{z}_{\text{slow}} = \frac{1}{K_{\text{exp}}}\sum_{j=\delta_t}^{\delta_t + K_{\text{exp}} - 1} C_{\text{slow}} \mathbf{x}_{t - j}$, forms innovation $e_{\text{slow}} = R_{\text{slow}} s_{\text{slow}} + G_{\text{slow}}\bar{a}_{\text{slow}} - \hat{z}_{\text{slow}}$, and updates $\mathbf{x}_{t|t} \leftarrow \mathbf{x}_{t|t} + A_{\text{struct}}^{\delta_t} K_{\text{slow}} e_{\text{slow}}$ without staleness phase-lag oscillation.
  - **CACAO Matrix Export (`export_cacao_matrices(n_taps=M)`)**: Unrolls the linear time-invariant modal filter at frozen epoch parameters into explicit multi-tap FIR/IIR tensor tables `(R_eff_taps, B_cmd_taps)` (or exact state-space `(A_cl, B_fast, C_cmd, D_cmd)` matrices) verifiable within `1e-6` against stateful `forward`.

### 8. Two-Stage Small-Gain $\mathcal{H}_\infty$ Synthesis & `Trainer` `rollout_mode="on_sky"` BPTT

- **Stage 1 — Exact Discrete-Equivalent Spectral / POL Synthesis (`PSD.py` + `Temporal.py`)**:
  - Fix `PSD.py` to infer `dtype` and `device` from inputs instead of hardcoding `torch.float32`, and add `zoh_plant_transfer_function(freqs_hz, fs_hz, delay_frames, tau_rise_frames, ...)` computing the exact discrete-equivalent frequency response $G_{\text{ZOH}}(e^{j\omega})$ of `MarkovZOHActuatorEngine` + exposure integration.
  - Evaluate the effective Youla-POL filter transfer matrix $Q(e^{j\omega_k}) : \hat{z}^{\text{POL}}(e^{j\omega_k}) \mapsto u(e^{j\omega_k})$ on a grid of $N_\omega$ frequencies $\omega_k \in [0, \pi]\text{ rad/frame}$ against a conservative diagonal/low-rank plant-uncertainty envelope $\Delta G_{\max}(e^{j\omega_k})$ covering relative optical-gain uncertainty $\delta_g$, latency jitter $\delta_\tau |\!1 - e^{-j\omega_k}\!|$, and rise-time mismatch $\delta_{\tau_{\text{rise}}}$.
  - Enforce the **Small-Gain $\mathcal{H}_\infty$ Stability Barrier** via smooth spectral rescaling / log-barrier penalty:
    $$\max_{\omega_k \in [0, \pi]} \sigma_{\max}\!\big(Q(e^{j\omega_k})\,\Delta G_{\max}(e^{j\omega_k})\big) \le \gamma_{\text{sg}} < 1 \qquad (\text{default } \gamma_{\text{sg}} = 0.80),$$
    guaranteeing $\det(I + Q(z)\Delta G(z)) \neq 0$ for all $|z| \ge 1$ whenever $\|\Delta G\| \le \|\Delta G_{\max}\|$.
  - `DynamicTwinCalibrator.step_online` invokes this fast Stage 1 update whenever new lag-demodulated twin parameters $(\hat{\theta}_k, \hat{\mu}_\tau, \hat{\sigma}_\tau, \hat{\tau}_{\text{rise}}, \hat{\mathbf{g}})$ and recent POL modal autocovariances arrive, refreshing `R_spatial`, `G_modal`, `P_DM_lead`, and predictor gains online.
- **Stage 2 — `Trainer.closed_loop_loss(..., bptt=True, rollout_mode="on_sky")` Fine-Tuning**:
  - Keep `rollout_mode="instantaneous"` (or legacy `bptt=False`) available for single-frame backward compatibility, while adding `rollout_mode="on_sky"` (recommended default for temporal predictors):
    1. Validate `closed_loop_iterations >= burn_in + 1` with default `burn_in = int(math.floor(max_delay)) + 1` so every penalized step has an active causal gradient path from earlier `model(frames)` outputs (preventing zero-grad `RuntimeError`s on pre-delay frames) and skip calling `model(frames)` on the terminal evaluation frame where its command cannot reach the DM before rollout end.
    2. Call `model.reset()` at rollout start when available; when `getattr(model, "direct_command", False)` is `True`, dispatch `u_modal = z_output` directly into `(DropStaleRTCDelay, MarkovZOHActuatorEngine)` without applying `Trainer`'s redundant outer `leak/gain` integrator.
    3. Pre-sample latency trajectories inside `Trainer.draw_step` (`StepDraw.delay_draws`) so all parallel models in `train_many` face identical stochastic latency sequences, and temporarily set `requires_grad_(False)` (or save/restore `.grad`) on non-optimized twin modules (`delay`, `dm_dynamics`, `dm`, `wfs`) during `_train_step` so twin parameters never accumulate leaked `.grad` buffers.
    4. Minimize post-burn-in pupil-masked science residual OPD variance + analytical intra-exposure actuator smearing (`dm` variance propagation of `a_exp_var`) + command slew penalty $\lambda_{\text{slew}}\|u_i - u_{i-1}\|^2$ + Small-Gain $\mathcal{H}_\infty$ barrier under optional per-draw domain randomization of $(\delta\theta_{\text{DM}}, \delta g_{\text{opt}}, \delta\tau, \delta\tau_{\text{rise}})$.

## Risks / Trade-offs

- **[Sub-exposure $Q > 1$ rolling-shutter optical cost scales as $M \times$ WFS FFTs]** -> Mitigation: Default `Q = 1, shutter_mode = "global"` keeps zero overhead; when rolling-shutter / sub-exposure blur is enabled, batch all $M \le 4$ nodes into a single `(M * B, Nres, Nres)` GPU/MPS `torch.fft` call and pair with `checkpoint_wfs=True` during multi-step BPTT.
- **[Near-critical damping $\zeta \to 1$ or $\Delta/\tau_{\text{rise}} \to 0$ numerical cancellation in analytical ODE integrals]** -> Mitigation: Use branch-free Taylor polynomial blends around $\Delta/\tau_{\text{rise}} < 10^{-4}$ and $|\zeta - 1| < 10^{-3}$ verified via double-precision `torch.autograd.gradcheck` right at the transition points.
- **[SVD rank truncation in Path B IV if $r$ is too small]** -> Mitigation: Default $r = \min(N_{\text{act}}, (L_{\max} + 1) N_p)$ when $(L_{\max} + 1) N_p \le 48$ (exact zero-truncation IV!) and cap to configurable `max_iv_rank` (e.g., `32` or `64` capturing `>99.9%` singular energy) for large probe banks.
- **[Branch-local removal of `DifferentiableDelayLine` and `DMSettlingFilter`]** -> Mitigation: Both classes exist only on unmerged `feat/temporal-differentiability`; update all internal callers, tests, docs, and `DynamicTwinCalibration.ipynb` atomically within this change while leaving `AI4AO/Utils.py:DelayLine` completely untouched.

## Migration Plan

1. Merge `feat/mps-compatibility` into `feat/temporal-differentiability` and run the full existing `pytest` suite to establish a clean green baseline.
2. Replace `DifferentiableDelayLine` and `DMSettlingFilter` in `AI4AO/Temporal.py` and `AI4AO/__init__.py` with `MarkovZOHActuatorEngine` and `DropStaleRTCDelay`, and upgrade `catmull_rom_interp` and `DMEpochSchedule`.
3. Add sub-exposure / rolling-shutter integration to `TorchPropagator.WFS`, non-mutating sub-frame `at_offset` to `InfinitePhaseScreen`, and dtype-clean discrete ZOH transfer helpers to `PSD.py`.
4. Upgrade `DynamicTwinCalibrator` (Path A Split-Graph Adjoint + tridiagonal KL + Poisson-RON ELBO; Path B Full-Modal SVD IV + POL probe cancellation + row-skewed `expected_lag_kernel`; `step_online` temporal reconstructor refresh).
5. Implement `TemporalPOLReconstructor`, Small-Gain $\mathcal{H}_\infty$ synthesis, and `Trainer` `rollout_mode="on_sky"` BPTT + `StepDraw` synchronization.
6. Update all tests, `Tutorials/Advanced/SystemDesign/DynamicTwinCalibration.ipynb`, and Sphinx docs, and verify `openspec validate --strict` and `pytest` pass cleanly.
