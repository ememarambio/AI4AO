# Design

## Context

See `proposal.md` for motivation and `specs/temporal-differentiability/spec.md` for normative requirements.

On `main` (`bc2dcfb`), `AI4AO` provides a unified optical-train backbone (`AI4AO/TorchPropagator.py`, `P0 -> F1 -> P2 -> F3`) that already rebuilds `BuildMask()` and `BuildReferenceIntensity()` on the active autograd graph when `wfs.training` is `True`, and registers `load_state_dict` post-hooks on both `WFS` and `DeformableMirror`. Four architectural constraints shape temporal differentiability:
1. **Stateless spatial DM contract**: `DeformableMirror.forward(coefs)` (`AI4AO/DeformableMirror.py`) is stateless across 30+ notebooks and rebuilds `self.IF` `(totalAct, Nres, Nres)` inside `MakeZonalModes()` only when `self.training` is `True` or a parameter setter runs. Building a 4D per-millisecond `(W, totalAct, Nres, Nres)` tensor on a `16x16` (`~200`-actuator) DM over long windows would consume gigabytes of VRAM unnecessarily when physical DM drift occurs on `10–30 s` timescales.
2. **Non-differentiable delay & detached loop**: `Utils.DelayLine` uses `collections.deque` and `math.floor(delay)`, blocking gradients wrt `delay`, while `Trainer.closed_loop_loss` detaches `z_output` and wraps state transitions in `torch.no_grad()`.
3. **Closed-loop turbulence bias**: Under closed-loop atmospheric turbulence, DM commands correlate with the residual wavefront; fitting a twin directly to raw `(c_t, I_t)` pairs without isolating known probe excitations biases the interaction matrix (`Ideas/22`).
4. **Double-precision `gradcheck` invariants**: `DeformableMirror` and `TorchPropagator.WFS` still construct several internal tensors with hardcoded `torch.float32` / `torch.cfloat`, which breaks `.double()` propagation required for `torch.autograd.gradcheck` in `float64`/`complex128`.

## Goals / Non-Goals

**Goals:**
- Composable, `gradcheck`-verified (`float64`/`complex128`) temporal `nn.Module` primitives for fractional subsystem delays, mean-reverting stochastic latency, 1st-order DM actuator settling, and epoch-scheduled DM parameter drift.
- Memory-bounded `O(1)` influence-function evaluation per epoch (`1x MakeZonalModes()` per epoch) scaling cleanly to `16x16` ALPAO-class DMs and `10–30 s` closed-loop update cadences.
- Dual calibration engines in `DynamicTwinCalibrator`: chunked Gaussian variational ELBO smoothing on turbulence-free streams (recovering per-frame $\hat{\tau}_{1:T}$ and full AR(1) $(\mu_\tau, \alpha, \sigma_\tau)$ without $\sigma_\tau \to 0$ collapse) and constant-memory lag-resolved probe demodulation under closed-loop turbulence (with online `R_k` hot-swapping).
- Zero breaking changes to existing `DeformableMirror`, `TwinCalibrator`, `Utils.DelayLine`, or default `Trainer` behavior.

**Non-Goals:**
- Passive dither-free closed-loop tomography (jointly inverting unknown multi-layer frozen-flow phase screens alongside twin drift).
- Time-varying WFS mask parameters or sub-exposure pyramid modulation smearing in v1 (`WFS` optics stay static during dynamic DM/delay fits).
- Nonlinear DM hysteresis or multi-pole structural resonances beyond 1st-order exponential settling.

## Decisions

### 1. Composable Module Architecture (`Temporal.py` + `DynamicTwinCalibrator.py`)

```text
  AI4AO/Temporal.py                        AI4AO/DynamicTwinCalibrator.py
  +----------------------------------+     +------------------------------------+
  | catmull_rom_weights / _interp    |     | ProbeLagAccumulator                |
  | DifferentiableDelayLine          |---->| DynamicTwinCalibrator(wfs, dm, ..) |
  | MeanRevertingDelay               |     |   .fit_stream_variational(...)     |
  | DMSettlingFilter                 |     |   .fit_lag_demodulated(...)        |
  | DMEpochSchedule                  |     |   .step_online(...) -> R_k swap    |
  +----------------------------------+     +------------------------------------+
                   |
                   v (opt-in hooks)
  AI4AO/Trainer.py (delay=..., dm_settling=..., bptt=True, checkpoint_wfs=...)
```

- All temporal state and schedules live in `AI4AO/Temporal.py` and `AI4AO/DynamicTwinCalibrator.py` rather than adding stateful buffers inside `DeformableMirror` or expanding the 1,065-line `TwinCalibrator.py`.
- *Rationale*: Preserves `DeformableMirror`'s stateless spatial mapping contract everywhere else in the repository and isolates every temporal component for independent `float64` `gradcheck` testing.
- *Alternatives considered*: Adding optional stateful histories and epoch tables directly onto `DeformableMirror` and `TwinCalibrator` (rejected: couples static calibration to temporal state management and risks subtle state-reset bugs in existing notebooks).

### 2. 4-Tap Catmull-Rom ($C^1$) Cubic Kernel for Fractional Delays and Trajectory Interpolation

For a continuous lag $\tau \in [0, D_{\max} - 2]$ decomposed into integer base $k = \lfloor \tau \rfloor$ and fractional part $u = \tau - k \in [0, 1)$, `DifferentiableDelayLine` gathers 4 history taps at clamped indices $(\max(k - 1, 0),\; k,\; k + 1,\; \min(k + 2, D_{\max} - 1))$ from a tensor buffer `H` of shape `(B, D_max, *S)` (newest sample at index `0`, unread slots zero-initialized) and weights them with the Keys ($a = -0.5$) Catmull-Rom cubic polynomials:
$$w_{-1}(u) = -\tfrac{1}{2}u + u^2 - \tfrac{1}{2}u^3, \qquad w_0(u) = 1 - \tfrac{5}{2}u^2 + \tfrac{3}{2}u^3,$$
$$w_1(u) = \tfrac{1}{2}u + 2u^2 - \tfrac{3}{2}u^3, \qquad w_2(u) = -\tfrac{1}{2}u^2 + \tfrac{1}{2}u^3.$$

- Each `push(x)` updates the history buffer out-of-place (`torch.cat([x.unsqueeze(1), H[:, :-1]], dim=1)`) so autograd backpropagates cleanly through arbitrary unroll lengths without in-place version-counter errors.
- Separate `DifferentiableDelayLine` instances can be placed on `RTC -> DM` and `WFS -> RTC` links in simulation or lumped onto `cmd -> WFS` during calibration when intermediate timestamps are absent.
- *Rationale*: At every integer lag ($u = 0$), $w = (0, 1, 0, 0)$, reproducing `Utils.DelayLine` bit-identically. Unlike 2-tap linear interpolation—whose derivative wrt $\tau$ jumps discontinuously at every integer lag and attenuates Nyquist content at $u = 0.5$—Catmull-Rom has a continuous derivative across integer knots ($\dot{w}(0) = (-\tfrac{1}{2}, 0, +\tfrac{1}{2}, 0)$), ensuring smooth gradient descent and passing `gradcheck` across integer boundaries.
- *Alternatives considered*: 2-tap linear interpolation (rejected: non-differentiable kinks at integer frame delays); full-buffer windowed sinc (rejected: wider support requires larger `D_max` padding for short delays).

### 3. Bounded Reparameterized AR(1) Delay (`MeanRevertingDelay`) & Analytical Variational KL

Stochastic latency is modeled in unconstrained latent space $z_t$ by a stationary AR(1) / discrete Ornstein-Uhlenbeck recursion:
$$z_0 = \mu_z + \frac{\sigma_z}{\sqrt{1 - \alpha^2}}\,\epsilon_0, \qquad z_t = (1 - \alpha)\mu_z + \alpha z_{t-1} + \sigma_z \epsilon_t \quad (t \ge 1), \qquad \epsilon_t \sim \mathcal{N}(0, 1),$$
with learnable raw parameters $(\mu_z,\; \tilde{\alpha},\; \tilde{\sigma}_z)$ mapped via $\alpha = \operatorname{sigmoid}(\tilde{\alpha}) \in (0, 1)$ and $\sigma_z = \operatorname{softplus}(\tilde{\sigma}_z) + 10^{-6}$, then bounded smoothly into valid buffer range via $\tau_t = \tau_{\max}\,\operatorname{sigmoid}(z_t) \in (0, \tau_{\max})$ with $\tau_{\max} \le D_{\max} - 2$.

For Path A's variational posterior $q(z_{1:T}) = \prod_{t=1}^T \mathcal{N}(z_t;\, m_t, s_t^2)$ ($s_t = \operatorname{softplus}(\tilde{s}_t) + 10^{-6}$), the exact Gaussian KL divergence $\operatorname{KL}(q \,\|\, p)$ is computed analytically in closed form without Monte Carlo variance:
$$\operatorname{KL}(q \,\|\, p) = \frac{1}{2}\!\left[\log\frac{v_0}{s_1^2} + \frac{s_1^2 + (m_1 - \mu_z)^2}{v_0} - 1\right] + \frac{1}{2}\sum_{t=2}^T \!\left[\log\frac{\sigma_z^2}{s_t^2} + \frac{s_t^2 + \alpha^2 s_{t-1}^2 + \big(m_t - \mu_z - \alpha(m_{t-1} - \mu_z)\big)^2}{\sigma_z^2} - 1\right],$$
where $v_0 = \sigma_z^2 / (1 - \alpha^2)$.

- *Rationale*: Naive joint MAP optimization over point estimates $z_{1:T}$ and $\sigma_z$ suffers from density collapse ($z_t \to \mu_z, \sigma_z \to 0 \implies -\log p \to -\infty$). Carrying posterior uncertainty $s_t$ on every frame resolves the degeneracy: uninformative frames ($\Delta c_t \approx 0$) retain prior uncertainty $s_t > 0$, keeping $\sigma_z$ well-posed and strictly positive.
- *Alternatives considered*: Point-estimate MAP with fixed $\sigma_z$ (rejected: cannot learn the magnitude of hardware delay jitter from data); neural 1D-CNN encoder $q_\phi(z_t \mid c, I)$ (rejected: unnecessary architectural complexity and optimization overhead when direct `(T,)` tensors `(m, log_s)` have only `2T` scalars).

### 4. `DMSettlingFilter` and `DMEpochSchedule` (`1x MakeZonalModes` per Epoch)

- **`DMSettlingFilter`**: Maintains actuator state `a` `(B, totalAct)` updated out-of-place via $a_t = (1 - \beta) a_{t-1} + \beta u_t$. Learnable `_logit_beta` has shape `(1,)` (`per_actuator=False`) or `(totalAct,)` (`per_actuator=True`), with $\beta = \operatorname{sigmoid}(\text{\_logit\_beta}) \in (0, 1)$ (plus an exact `instantaneous=True` / `beta=1.0` fast path).
- **`DMEpochSchedule`**: Accepts a `DeformableMirror`, number of epochs `K`, epoch boundary/center timestamps, and a list of active parameter names (defaulting to relay geometry + global coupling/settling). It stores a `(K, ...)` `nn.ParameterDict` in the DM's native scaled space (`_rotationAngle`, `_grid_shift`, `_radialScaling`, `_tangentialScaling`, `_anamorphosisAngle`, `_sign`, `_moffatParameter`, `_mechCoupling`, plus settling `_logit_beta`).
  - To evaluate epoch $k$, `DMEpochSchedule.build_epoch_if(k)` temporarily binds epoch $k$'s raw tensors into the DM's influence-function formula **once**, returning `IF_k` `(totalAct, Nres, Nres)` on the active autograd graph without mutating unrelated epochs. All frames $t$ belonging to epoch $k$ contract against that single `IF_k` via `torch.einsum('btc,cwh->btwh', a_epoch, IF_k)`.
  - Smoothness prior: $\mathcal{R}_{\text{rw}} = \sum_{\text{name}} w_{\text{name}} \sum_{k=1}^{K-1} \|\tilde{\theta}_{k,\text{name}} - \tilde{\theta}_{k-1,\text{name}}\|^2$.
  - Post-fit continuous evaluation `.at_time(t)` applies `catmull_rom_interp` over epoch centers $t_0, \dots, t_{K-1}$ and maps back to physical units (`deg`, `m`, `%`).

### 5. Dual Calibration Engines in `DynamicTwinCalibrator`

1. **Path A — `fit_stream_variational` (Unsettled Bench / Internal Source)**:
   - Unrolls `commands` `(T, totalAct)` in contiguous chunks of length `chunk_size` (carrying detached `DifferentiableDelayLine` and `DMSettlingFilter` terminal states from chunk $c-1$ to chunk $c$ so memory stays $O(\text{chunk\_size})$).
   - At each step, draws reparameterized $z_t = m_t + s_t \xi_t$, reads $u_t = c(t - \tau(z_t))$, steps $a_t = (1-\beta_k)a_{t-1} + \beta_k u_t$, maps through `IF_k` (`1x` build per epoch overlapped by the chunk) + static `ref_opd`/`ref_pupil`, propagates noise-free through `wfs`, and minimizes dimensionless relative frame MSE (matching `Physics_loss`'s detached-scale normalization) plus $\lambda_{\text{kl}} \operatorname{KL}(q \,\|\, p) / T + \lambda_{\text{rw}} \mathcal{R}_{\text{rw}}$.

2. **Path B — `ProbeLagAccumulator` + `fit_lag_demodulated` / `step_online` (Turbulent Closed Loop)**:
   - During closed-loop operation (`c_t = u_t^{\text{ctrl}} + P p_t`, `P` `(totalAct, N_p)`, zero-mean white $p_t$ with diagonal variance $\sigma_p^2$), `ProbeLagAccumulator.update(frames, probes)` maintains a short probe FIFO of length $L_{\max} + 1$, running frame mean $\bar{I}$, and running cross-sums in $O(L_{\max} \cdot N_p \cdot N_{\text{det}}^2)$ constant memory (Optionally with exponential forgetting factor $\gamma \in (0, 1]$ for continuous streaming), yielding the empirical lagged response:
     $$H(\ell) = -\frac{1}{N} \sum_t (I_t - \bar{I})\, p_{t-\ell}^\top \Sigma_p^{-1}, \qquad \ell = 0, \dots, L_{\max}, \quad \text{shape } (L_{\max}+1, N_p, N_{\text{det}}, N_{\text{det}}).$$
   - To fit $(\theta_k, \mathbf{g}_k, \mu_z, \sigma_z, \beta_k)$ against $H(\ell)$ in milliseconds:
     - **Spatial response**: Compute noise-free push-pull `D_probe = wfs.BuildInteractionMatrix(dm_k(P.T), pupil=ref_pupil, opdOffset=ref_opd)` `(N_p, N_det, N_det)` multiplied by positive per-probe optical-gain nuisances $g_j = \operatorname{softplus}(\tilde{g}_j)$ (`1x` propagation batch per Adam step!).
     - **Deterministic expected temporal lag kernel**: Convolve the 4-tap Catmull-Rom delay weights $w(\tau(z))$ with the causal settling impulse response $\psi_{\beta_k}(r) = \beta_k (1 - \beta_k)^r$ ($r = 0, \dots, L_{\max}$) and integrate over $z \sim \mathcal{N}(\mu_z, \sigma_z^2)$ using fixed 9-node **Gauss-Hermite quadrature**:
       $$\bar{h}_k(\ell) = \sum_{q=1}^9 \omega_q \sum_{r=0}^{\ell} \psi_{\beta_k}(r)\, w_{\text{tap}}(\ell - r;\, \tau(\mu_z + \sqrt{2}\sigma_z \xi_q)), \qquad \ell = 0, \dots, L_{\max}.$$
       This quadrature is noise-free, microseconds-fast, and smoothly separates mean lag $\mu_\tau$ (centroid of $\bar{h}_k$), jitter spread $\sigma_\tau$ (symmetric broadening of $\bar{h}_k$), and DM settling $\beta_k$ (one-sided causal tail for $\ell > \mu_\tau$).
     - Minimize $\|H - \bar{h}_k[:, \text{None}, \text{None}, \text{None}] \cdot (g_k[:, \text{None}, \text{None}] \cdot D_{\text{probe}})\|_F^2 / \|H\|_F^2 + \lambda_{\text{rw}} \|\tilde{\theta}_k - \tilde{\theta}_{k-1}\|^2$.
   - **`rebuild_reconstruction_matrix(M2C, enable_grad=False)`**: Recomputes `wfs.BuildReconstructionMatrix(dm(M2C.T), ...)` (preserving autograd through `torch.linalg.pinv` when `enable_grad=True`, or under `no_grad` for fast online RTC hot-swapping in `step_online`).

### 6. Precision (`float64`/`complex128`) Cleanliness and Opt-in `Trainer` BPTT

- **Dynamic dtype propagation**: Replace hardcoded `torch.float32` / `torch.cfloat` allocations in `DeformableMirror` (coordinate buffers, `flip_matrix`, property setters, `ApplyMisreg`) and `TorchPropagator.WFS` (`wavelength` setter, `SetMask`, `BuildReferenceIntensity`, MFT/shift grids) with module-derived real/complex dtypes (`float64 <-> complex128`, `float32 <-> complex64`), ensuring `.double()` works end-to-end across `PyramidWFS`, `ZernikeWFS`, `FocalPlaneWFS`, and `DeformableMirror` without `NaN`s on masked pupils.
- **Opt-in `Trainer` hooks**: Extend `Trainer.closed_loop_loss`, `train_many`, `train`, `_rollout`, `evaluate_many`, and `evaluate` with keyword-only `bptt: bool = False`, `checkpoint_wfs: bool = False`, and `dm_settling: DMSettlingFilter | None = None`, while allowing `delay` to be `None`/float/int or a `DifferentiableDelayLine`/`MeanRevertingDelay` callable/factory. When `bptt=False`, `dm_settling=None`, and `delay` is numeric/`None`, execution follows the exact legacy code path. When `bptt=True`, `.detach()` and `torch.no_grad()` around the closed-loop state update and WFS/preprocessing step are lifted (with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` wrapping WFS + preprocessing when `checkpoint_wfs=True`).

## Risks / Trade-offs

- **[Stroke vs. optical-gain degeneracy in closed-loop turbulence]** -> On Pyramid WFSs, global DM stroke (`sign`) scales `D_probe` identically to uniform optical gain. Mitigation: Path B freezes global `sign` by default when per-probe optical-gain scalars `g` are enabled (mirroring `Ideas/21` and `Ideas/22`), while allowing per-actuator *relative* gain variations (zero-mean in log/raw space) or unfreezing `sign` on turbulence-free Path A streams.
- **[Unobservable per-frame delay when commands are static]** -> When $\Delta c_t = 0$, frame $t$ carries zero Fisher information about $\tau_t$. Mitigation: Path A's analytical AR(1) KL prior smoothly interpolates $m_t$ toward the conditional AR(1) expectation and keeps $s_t$ bounded at the prior std instead of diverging or collapsing $\sigma_z$.
- **[Exploding gradients or high VRAM under long `Trainer` BPTT]** -> Unrolling modulated `PyramidWFS` over many closed-loop steps multiplies FFT activation memory and can amplify unstable feedback modes. Mitigation: keep `bptt=False` as default, support `checkpoint_wfs=True` to trade 1 extra WFS forward for ~`80–90%` activation memory savings, and recommend truncated horizons (`closed_loop_iterations <= 10–20`) with gradient clipping.

## Migration Plan

All changes are additive and backward-compatible:
1. Existing `Utils.DelayLine`, `TwinCalibrator`, `DeformableMirror`, `WFS`, and default `Trainer` signatures and outputs remain unchanged.
2. Checkpoints saved by `DeformableMirror`, `WFS`, and `Trainer` keep identical `state_dict` keys.
