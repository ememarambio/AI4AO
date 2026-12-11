"""Dynamic digital-twin calibration under continuous-time ZOH dynamics,
CACAO preemption delays, rolling-shutter readout, and DM drift.

Provides two complementary calibration engines inside
:class:`DynamicTwinCalibrator`:

- **Path A** (:meth:`DynamicTwinCalibrator.fit_stream_variational`):
  split-graph adjoint chunked variational ELBO smoothing on unsettled,
  turbulence-free command/frame streams using :class:`MarkovZOHActuatorEngine`
  and :class:`DropStaleRTCDelay` tridiagonal Markov Gaussian posteriors
  ``(m, s, r)`` under calibrated Poisson + read-out noise variance.
- **Path B** (:class:`ProbeLagAccumulator`, :func:`cancel_probe_pol`,
  :func:`expected_lag_kernel`,
  :meth:`DynamicTwinCalibrator.fit_lag_demodulated`,
  :meth:`DynamicTwinCalibrator.step_online`): constant-memory streaming
  lag-resolved probe cross-correlation ``H(ell)`` and modal command-probe
  covariance ``G_z(d)`` under closed-loop atmospheric turbulence, SVD-reduced
  instrumental-variables (IV) forward matching with row-resolved rolling-shutter
  expected lag kernels, active RTC POL probe cancellation, and online
  reconstructor refresh (:meth:`DynamicTwinCalibrator.rebuild_reconstruction_matrix`).
"""

from dataclasses import dataclass
import math
from typing import Sequence

import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]

from .PSD import _s1_primitive, _s2_primitive
from .Temporal import (
    DMEpochSchedule,
    DropStaleRTCDelay,
    MarkovZOHActuatorEngine,
    TemporalPOLReconstructor,
    _inv_softplus,
)

# Exact 9-node Gauss-Hermite quadrature nodes xi_q and normalized weights W_q / sqrt(pi)
# such that E_{z ~ N(mu, sigma^2)}[f(z)] ~= sum_q omega_q * f(mu + sqrt(2) * sigma * xi_q).
_GH9_NODES = (
    -3.1909932017815276,
    -2.2665805845318431,
    -1.4685532892166679,
    -0.7235510187528376,
    0.0,
    0.7235510187528376,
    1.4685532892166679,
    2.2665805845318431,
    3.1909932017815276,
)
_GH9_WEIGHTS = (
    2.2345844007965886e-05,
    0.0027891413211079695,
    0.04991640676531521,
    0.2440975028945184,
    0.40634919414211527,
    0.2440975028945184,
    0.04991640676531521,
    0.0027891413211079695,
    2.2345844007965886e-05,
)


def _gh9_nodes_weights(device, dtype):
    nodes = torch.tensor(_GH9_NODES, device=device, dtype=dtype)
    weights = torch.tensor(_GH9_WEIGHTS, device=device, dtype=dtype)
    weights = weights / weights.sum()
    return nodes, weights


def _infer_working_dtype_device(*items):
    """Infer floating-point dtype and device from tensor arguments without forcing float64."""
    dtype = None
    device = None
    for item in items:
        if torch.is_tensor(item) and item.is_floating_point():
            if device is None:
                device = item.device
            if dtype is None or (item.dtype == torch.float64 and dtype != torch.float64):
                dtype = item.dtype
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device("cpu")
    return device, dtype


def _to_scalar_tensor(val, *, device, dtype) -> torch.Tensor:
    if torch.is_tensor(val):
        return val.to(device=device, dtype=dtype).reshape(())
    return torch.tensor(float(val), device=device, dtype=dtype)


def delay_moments_from_latent(mu_z, sigma_z, tau_max: float, *, tau_min: float = 0.0):
    """Expected delay ``(mu_tau, sigma_tau)`` in frames for
    ``tau = tau_min + (tau_max - tau_min) * sigmoid(z)``, ``z ~ N(mu_z, sigma_z**2)``,
    via 9-node Gauss-Hermite quadrature.

    Parameters
    ----------
    mu_z : float or torch.Tensor
        Latent Gaussian mean.
    sigma_z : float or torch.Tensor
        Latent Gaussian standard deviation (``>= 0``).
    tau_max : float
        Upper delay bound in frames (must be ``> tau_min``).
    tau_min : float, optional
        Hard dead-time lower bound in frames (default ``0.0``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(mu_tau, sigma_tau)`` in frames, differentiable with respect to
        ``(mu_z, sigma_z)``.
    """
    if tau_min < 0.0 or tau_max <= tau_min:
        raise ValueError(f"Expected 0 <= tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}")
    device, dtype = _infer_working_dtype_device(mu_z, sigma_z)
    mu_t = _to_scalar_tensor(mu_z, device=device, dtype=dtype)
    sig_t = _to_scalar_tensor(sigma_z, device=device, dtype=dtype)

    nodes, weights = _gh9_nodes_weights(device, dtype)
    z_q = mu_t + math.sqrt(2.0) * sig_t * nodes
    tau_q = float(tau_min) + (float(tau_max) - float(tau_min)) * torch.sigmoid(z_q)
    mean_tau = (weights * tau_q).sum()
    var_tau = (weights * (tau_q - mean_tau).pow(2)).sum()
    std_tau = torch.sqrt(var_tau.clamp_min(1e-18))
    return mean_tau, std_tau


def expected_lag_kernel(
    mu_z,
    sigma_z,
    tau_rise=0.0,
    *,
    tau_min: float = 0.0,
    tau_max: float = 4.0,
    L_max: int = 4,
    d_exp: float = 1.0,
    loop_step_offset: int = 0,
    row_lags: torch.Tensor | None = None,
    omega_0=None,
    zeta=None,
    creep_alphas=None,
    creep_taus=None,
) -> torch.Tensor:
    """Deterministic 9-node Gauss-Hermite expected continuous-time ZOH lag kernel.

    Evaluates the exact analytical exposure-averaged impulse response of
    :class:`MarkovZOHActuatorEngine` to a unit ZOH command pulse held on
    :math:`[\\tau(z),\\, \\tau(z) + 1)` over detector exposure window
    :math:`[t_{\\text{hi}}(\\ell, y) - d_{\\text{exp}},\\, t_{\\text{hi}}(\\ell, y)]`,
    with :math:`t_{\\text{hi}}(\\ell, y) = \\ell + 1 - \\text{loop\\_step\\_offset} - \\Delta\\tau_{\\text{row}}(y)`,
    and integrates over :math:`z \\sim \\mathcal{N}(\\mu_z, \\sigma_{z,\\text{marginal}}^2)`
    using 9-node Gauss-Hermite quadrature with
    :math:`\\tau(z) = \\tau_{\\min} + (\\tau_{\\max} - \\tau_{\\min})\\operatorname{sigmoid}(z)`.

    Supports instantaneous (``tau_rise = 0``), 1st-order (``tau_rise > 0``),
    2nd-order membrane resonance (``omega_0``, ``zeta``), and additive Prony
    viscoelastic creep (``creep_alphas``, ``creep_taus``), as well as global or
    row-resolved sCMOS rolling-shutter readout skews ``row_lags``.

    Parameters
    ----------
    mu_z : float or torch.Tensor
        Latent delay mean.
    sigma_z : float or torch.Tensor
        Marginal latent delay standard deviation (``>= 0``).
    tau_rise : float or torch.Tensor, optional
        1st-order actuator rise time in frames (``>= 0``, default ``0.0``).
        Ignored when ``omega_0`` and ``zeta`` are both supplied.
    tau_min : float, optional
        Hard dead-time lower bound in frames (default ``0.0``).
    tau_max : float, optional
        Upper delay bound in frames (default ``4.0``).
    L_max : int, optional
        Maximum lag index (output has length ``L_max + 1`` for lags ``0..L_max``).
    d_exp : float, optional
        Exposure integration fraction in ``(0, 1]`` frames (default ``1.0``).
    loop_step_offset : int, optional
        Integer frame offset between command dispatch and first observable
        detector frame (default ``0``; use ``1`` when WFS readout precedes
        command dispatch inside the loop tick).
    row_lags : torch.Tensor, optional
        Optional 1-D detector-row backward rolling-shutter lag offsets
        :math:`\\Delta\\tau_{\\text{row}}(y) \\ge 0` of shape ``(H_det,)`` in frames
        (as returned by :meth:`AI4AO.TorchPropagator.WFS.row_skew_lags`).
        When provided, output has shape ``(L_max + 1, H_det, 1)``; when ``None``,
        output has shape ``(L_max + 1,)``.
    omega_0, zeta : float or torch.Tensor, optional
        Optional 2nd-order resonance frequency (rad/frame) and damping ratio.
    creep_alphas, creep_taus : sequence or torch.Tensor, optional
        Optional Prony creep amplitudes and time constants (frames).

    Returns
    -------
    torch.Tensor
        Expected impulse-response kernel of shape ``(L_max + 1,)`` (global
        shutter) or ``(L_max + 1, H_det, 1)`` (row-resolved rolling shutter).

    Examples
    --------
    >>> import torch
    >>> from AI4AO.DynamicTwinCalibrator import expected_lag_kernel
    >>> h = expected_lag_kernel(0.0, 0.0, 0.0, tau_min=0.0, tau_max=4.0, L_max=4)
    >>> [round(v, 4) + 0.0 for v in h.tolist()]
    [0.0, 0.0, 1.0, 0.0, 0.0]
    """
    if L_max < 0:
        raise ValueError(f"L_max must be >= 0, got {L_max}")
    if loop_step_offset < 0:
        raise ValueError(f"loop_step_offset must be >= 0, got {loop_step_offset}")
    if tau_min < 0.0 or tau_max <= tau_min:
        raise ValueError(f"Expected 0 <= tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}")
    if not (0.0 < float(d_exp) <= 1.0):
        raise ValueError(f"d_exp must lie in (0, 1], got {d_exp}")
    if (omega_0 is None) != (zeta is None):
        raise ValueError("omega_0 and zeta must either both be provided or both be None.")
    if (creep_alphas is None) != (creep_taus is None):
        raise ValueError("creep_alphas and creep_taus must either both be provided or both be None.")

    device, dtype = _infer_working_dtype_device(
        mu_z, sigma_z, tau_rise, row_lags, omega_0, zeta, creep_alphas, creep_taus
    )
    mu_t = _to_scalar_tensor(mu_z, device=device, dtype=dtype)
    sig_t = _to_scalar_tensor(sigma_z, device=device, dtype=dtype)
    d_exp_f = float(d_exp)

    nodes, omega = _gh9_nodes_weights(device, dtype)
    z_q = mu_t + math.sqrt(2.0) * sig_t * nodes  # (9,)
    tau_q = float(tau_min) + (float(tau_max) - float(tau_min)) * torch.sigmoid(z_q)  # (9,)

    lags = torch.arange(int(L_max) + 1, device=device, dtype=dtype)
    base_hi = lags + (1.0 - float(loop_step_offset))

    if row_lags is None:
        t_hi = base_hi.unsqueeze(-1)  # (L+1, 1)
        tau_b = tau_q.unsqueeze(0)  # (1, 9)
    else:
        rl = (
            row_lags.to(device=device, dtype=dtype).reshape(-1)
            if torch.is_tensor(row_lags)
            else torch.tensor(row_lags, device=device, dtype=dtype).reshape(-1)
        )
        t_hi = base_hi[:, None, None] - rl[None, :, None]  # (L+1, H_det, 1)
        tau_b = tau_q[None, None, :]  # (1, 1, 9)

    t_lo = t_hi - d_exp_f

    # 4 corners of ZOH pulse [tau, tau + 1) integrated over [t_lo, t_hi]
    a_hi = t_hi - tau_b
    a_lo = t_lo - tau_b
    b_hi = a_hi - 1.0
    b_lo = a_lo - 1.0

    def _boxcar_1st(tau_m_t: torch.Tensor) -> torch.Tensor:
        return (
            _s1_primitive(a_hi, tau_m_t)
            - _s1_primitive(a_lo, tau_m_t)
            - _s1_primitive(b_hi, tau_m_t)
            + _s1_primitive(b_lo, tau_m_t)
        ) / d_exp_f

    if omega_0 is None:
        tr_t = _to_scalar_tensor(0.0 if tau_rise is None else tau_rise, device=device, dtype=dtype)
        k_q = _boxcar_1st(tr_t)
    else:
        w0_t = _to_scalar_tensor(omega_0, device=device, dtype=dtype)
        ze_t = _to_scalar_tensor(zeta, device=device, dtype=dtype)
        sig_2 = ze_t * w0_t
        q_2 = (w0_t * w0_t) * (1.0 - ze_t * ze_t)
        k_q = (
            _s2_primitive(a_hi, w0_t, ze_t, sig_2, q_2)
            - _s2_primitive(a_lo, w0_t, ze_t, sig_2, q_2)
            - _s2_primitive(b_hi, w0_t, ze_t, sig_2, q_2)
            + _s2_primitive(b_lo, w0_t, ze_t, sig_2, q_2)
        ) / d_exp_f

    if creep_alphas is not None:
        ca = (
            creep_alphas.to(device=device, dtype=dtype).reshape(-1)
            if torch.is_tensor(creep_alphas)
            else torch.tensor(creep_alphas, device=device, dtype=dtype).reshape(-1)
        )
        ct = (
            creep_taus.to(device=device, dtype=dtype).reshape(-1)
            if torch.is_tensor(creep_taus)
            else torch.tensor(creep_taus, device=device, dtype=dtype).reshape(-1)
        )
        if ca.shape != ct.shape:
            raise ValueError(f"creep_alphas {tuple(ca.shape)} and creep_taus {tuple(ct.shape)} must match.")
        for p_idx in range(ca.shape[0]):
            k_q = k_q + ca[p_idx] * _boxcar_1st(ct[p_idx])

    k_avg = (k_q * omega).sum(dim=-1)
    if row_lags is not None:
        return k_avg.unsqueeze(-1)  # (L_max + 1, H_det, 1)
    return k_avg  # (L_max + 1,)


def cancel_probe_pol(
    frames_or_signals: torch.Tensor,
    a_probe_eff: torch.Tensor,
    D_probe: torch.Tensor,
    *,
    command_sign: float = -1.0,
) -> torch.Tensor:
    """Subtract the twin-predicted probe WFS signature before closed-loop reconstruction.

    Removes the known calibration probe's linear optical response from WFS
    detector frames or preprocessed signals prior to closed-loop control so
    the AO integrator does not fight the dither probe, preserving on-sky
    Strehl and suppressing probe-induced closed-loop rebound.

    Parameters
    ----------
    frames_or_signals : torch.Tensor
        Measured WFS detector frames of shape ``(..., H_det, W_det)`` or
        preprocessed WFS signals of shape ``(..., N_signals)``.
    a_probe_eff : torch.Tensor
        Effective delayed/settled probe amplitudes of shape ``(..., n_probes)``
        (global shutter) or ``(..., H_det, n_probes)`` (row-resolved rolling
        shutter with 2-D frames).
    D_probe : torch.Tensor
        Twin probe interaction matrix of shape ``(n_probes, H_det, W_det)`` for
        2-D frames or ``(n_probes, N_signals)`` for flattened 1-D signals.
    command_sign : float, optional
        Sign with which DM OPD enters the WFS residual (``-1.0`` for standard
        negative feedback ``residual = opd_atmos - opd_dm``, ``+1.0`` for
        ``opd_atmos + opd_dm``; default ``-1.0``).

    Returns
    -------
    torch.Tensor
        Probe-cancelled frames or signals matching ``frames_or_signals.shape``.
    """
    if not torch.is_tensor(frames_or_signals):
        raise TypeError("frames_or_signals must be a torch.Tensor.")
    dtype = frames_or_signals.dtype
    device = frames_or_signals.device
    a_t = a_probe_eff.to(device=device, dtype=dtype)
    D_t = D_probe.to(device=device, dtype=dtype)

    if D_t.ndim == 3:
        # 2-D detector frames: D_t is (n_probes, H_det, W_det)
        n_p, H_det, W_det = D_t.shape
        if frames_or_signals.ndim < 2 or frames_or_signals.shape[-2:] != (H_det, W_det):
            raise ValueError(
                f"frames_or_signals trailing shape {tuple(frames_or_signals.shape[-2:])} "
                f"does not match D_probe spatial shape {(H_det, W_det)}."
            )
        if a_t.ndim == frames_or_signals.ndim - 1 and a_t.shape[-1] == n_p:
            # Global shutter: a_t (..., n_p)
            probe_sig = torch.einsum("...p,phw->...hw", a_t, D_t)
        elif a_t.ndim == frames_or_signals.ndim and a_t.shape[-2:] == (H_det, n_p):
            # Row-resolved rolling shutter: a_t (..., H_det, n_p)
            probe_sig = torch.einsum("...hp,phw->...hw", a_t, D_t)
        else:
            raise ValueError(
                f"a_probe_eff shape {tuple(a_t.shape)} incompatible with frames "
                f"{tuple(frames_or_signals.shape)} and D_probe {tuple(D_t.shape)}."
            )
    elif D_t.ndim == 2:
        # Flattened WFS signals: D_t is (n_probes, N_signals)
        n_p, n_sig = D_t.shape
        if frames_or_signals.shape[-1] != n_sig or a_t.shape[-1] != n_p:
            raise ValueError(
                f"Expected signals (..., {n_sig}) and a_probe_eff (..., {n_p}) "
                f"for D_probe {tuple(D_t.shape)}, got {tuple(frames_or_signals.shape)} "
                f"and {tuple(a_t.shape)}."
            )
        probe_sig = torch.einsum("...p,ps->...s", a_t, D_t)
    else:
        raise ValueError(f"D_probe must be 2-D or 3-D, got {D_t.ndim}-D.")

    return frames_or_signals - float(command_sign) * probe_sig


class ProbeLagAccumulator:
    """Constant-memory streaming lag cross-correlation and modal command-probe
    covariance estimator for closed-loop probe demodulation (Path B).

    Maintains a length-``(L_max + 1)`` FIFO ring buffer of past white probes
    :math:`p_{t-\\ell}` and running sufficient statistics (with optional
    exponential forgetting ``forget in (0, 1]``) to estimate:

    1. Detector-space lag cross-correlation tensor
       :math:`H(\\ell) \\in \\mathbb{R}^{N_p \\times H_{\\text{det}} \\times W_{\\text{det}}}`:

       .. math::

           H(\\ell) = \\frac{\\text{sign}}{W_\\ell}
           \\sum_t w_t\\,(I_t - \\bar{I}_\\ell)\\,p_{t-\\ell}^\\top \\Sigma_p^{-1},

    2. Optional full-modal closed-loop command-probe covariance tensor
       :math:`G_z(d) \\in \\mathbb{R}^{N_{\\text{modes}} \\times N_p}` (when
       ``modal_commands`` are passed to :meth:`update`):

       .. math::

           G_z(d) = \\frac{1}{W_{z,d}}
           \\sum_t w_t\\,(z_{\\text{ctrl}, t} - \\bar{z}_d)\\,p_{t-d}^\\top \\Sigma_p^{-1}.

    Parameters
    ----------
    L_max : int
        Maximum lag index (accumulates lags ``0, 1, ..., L_max``).
    n_probes : int
        Number of orthogonal/independent probe channels ``N_p``.
    frame_shape : tuple[int, int]
        Detector frame dimensions ``(H_det, W_det)``.
    n_modes : int, optional
        Number of controlled modal channels for ``G_z(d)`` accumulation. If
        omitted, inferred automatically on the first :meth:`update` call that
        supplies ``modal_commands``.
    probe_std : float or torch.Tensor, optional
        Known probe standard deviation (scalar or length ``n_probes``). Used
        for exact :math:`\\Sigma_p^{-1}` normalization; if both ``probe_std``
        and ``probe_cov_inv`` are ``None``, empirical probe covariance is used.
    probe_cov_inv : torch.Tensor, optional
        Known inverse probe covariance matrix ``(n_probes, n_probes)``.
    command_sign : float, optional
        Sign with which DM OPD enters WFS residual (``-1.0`` for standard
        negative feedback ``residual = opd_atmos - opd_dm``, ``+1.0`` for
        ``opd_atmos + opd_dm``; default ``-1.0``).
    forget : float, optional
        Exponential forgetting factor in ``(0, 1]`` applied per :meth:`update`
        call (``1.0`` = exact unweighted average, default ``1.0``).
    device : torch.device or str, optional
        Accumulator tensor device.
    dtype : torch.dtype, optional
        Accumulator tensor dtype (default ``torch.float32``).
    """

    def __init__(
        self,
        L_max: int,
        n_probes: int,
        frame_shape: tuple[int, int],
        *,
        n_modes: int | None = None,
        probe_std=None,
        probe_cov_inv=None,
        command_sign: float = -1.0,
        forget: float = 1.0,
        device=None,
        dtype=torch.float32,
    ):
        if L_max < 0:
            raise ValueError(f"L_max must be >= 0, got {L_max}")
        if n_probes < 1:
            raise ValueError(f"n_probes must be >= 1, got {n_probes}")
        if n_modes is not None and n_modes < 1:
            raise ValueError(f"n_modes must be >= 1, got {n_modes}")
        if not (0.0 < forget <= 1.0):
            raise ValueError(f"forget must lie in (0, 1], got {forget}")
        if len(frame_shape) != 2:
            raise ValueError(f"frame_shape must be (H, W), got {frame_shape}")

        self.L_max = int(L_max)
        self.n_probes = int(n_probes)
        self.n_modes = None if n_modes is None else int(n_modes)
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        self.command_sign = float(command_sign)
        self.forget = float(forget)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.dtype = dtype

        if probe_cov_inv is not None:
            inv_t = torch.as_tensor(probe_cov_inv, device=self.device, dtype=self.dtype)
            if inv_t.shape != (self.n_probes, self.n_probes):
                raise ValueError(
                    f"probe_cov_inv must have shape {(self.n_probes, self.n_probes)}, "
                    f"got {tuple(inv_t.shape)}"
                )
            self._probe_cov_inv = inv_t
            self._probe_var = None
        elif probe_std is not None:
            std_t = torch.as_tensor(probe_std, device=self.device, dtype=self.dtype)
            if std_t.ndim == 0:
                std_t = std_t.expand(self.n_probes)
            elif std_t.shape != (self.n_probes,):
                raise ValueError(f"probe_std must be scalar or ({self.n_probes},), got {tuple(std_t.shape)}")
            if torch.any(std_t <= 0):
                raise ValueError("probe_std must be strictly positive.")
            self._probe_cov_inv = None
            self._probe_var = std_t.pow(2)
        else:
            self._probe_cov_inv = None
            self._probe_var = None

        self.reset()

    def _init_modal_buffers(self, n_modes: int):
        L_bins = self.L_max + 1
        self.n_modes = int(n_modes)
        self._W_z = torch.zeros(L_bins, device=self.device, dtype=self.dtype)
        self._mean_z = torch.zeros((L_bins, self.n_modes), device=self.device, dtype=self.dtype)
        self._S_zp = torch.zeros(
            (L_bins, self.n_modes, self.n_probes), device=self.device, dtype=self.dtype
        )

    def reset(self):
        """Clear accumulated sufficient statistics and probe history ring buffer."""
        L_bins = self.L_max + 1
        H, W = self.frame_shape
        self._W = torch.zeros(L_bins, device=self.device, dtype=self.dtype)
        self._mean_I = torch.zeros((L_bins, H, W), device=self.device, dtype=self.dtype)
        self._S_fp = torch.zeros((L_bins, self.n_probes, H, W), device=self.device, dtype=self.dtype)
        self._S_pp = torch.zeros((L_bins, self.n_probes, self.n_probes), device=self.device, dtype=self.dtype)
        self._probe_ring: list[torch.Tensor] = []
        self._steps = 0
        if self.n_modes is not None:
            self._init_modal_buffers(self.n_modes)
        else:
            self._W_z = None
            self._mean_z = None
            self._S_zp = None
        return self

    @property
    def num_steps(self) -> int:
        """Number of :meth:`update` ticks ingested since construction or :meth:`reset`."""
        return self._steps

    @property
    def has_modal_covariance(self) -> bool:
        """Whether modal closed-loop commands have been accumulated into ``G_z``."""
        return self._W_z is not None and bool(torch.any(self._W_z > 0))

    @torch.no_grad()
    def update(
        self,
        frames: torch.Tensor,
        probes: torch.Tensor,
        *,
        modal_commands: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ):
        """Ingest one frame tick ``frames`` ``(B, H, W)`` (or ``(H, W)``),
        white dither ``probes`` ``(B, N_p)`` (or ``(N_p,)``), and optional
        closed-loop controller ``modal_commands`` ``(B, N_modes)`` (or ``(N_modes,)``).
        """
        f_t = frames.detach().to(device=self.device, dtype=self.dtype)
        p_t = probes.detach().to(device=self.device, dtype=self.dtype)
        if f_t.ndim == 2:
            f_t = f_t.unsqueeze(0)
        if p_t.ndim == 1:
            p_t = p_t.unsqueeze(0)
        if f_t.shape[1:] != self.frame_shape:
            raise ValueError(f"Expected frame shape (*, {self.frame_shape}), got {tuple(f_t.shape)}")
        if p_t.shape != (f_t.shape[0], self.n_probes):
            raise ValueError(f"Expected probes shape {(f_t.shape[0], self.n_probes)}, got {tuple(p_t.shape)}")

        B = f_t.shape[0]
        if weights is None:
            w_t = torch.ones(B, device=self.device, dtype=self.dtype)
        else:
            w_t = weights.detach().to(device=self.device, dtype=self.dtype).reshape(-1)
            if w_t.shape != (B,):
                raise ValueError(f"Expected weights shape ({B},), got {tuple(w_t.shape)}")

        z_t = None
        if modal_commands is not None:
            z_t = modal_commands.detach().to(device=self.device, dtype=self.dtype)
            if z_t.ndim == 1:
                z_t = z_t.unsqueeze(0)
            if z_t.ndim != 2 or z_t.shape[0] != B:
                raise ValueError(
                    f"Expected modal_commands shape ({B}, n_modes), got {tuple(z_t.shape)}"
                )
            if self._S_zp is None:
                self._init_modal_buffers(z_t.shape[1])
            elif z_t.shape[1] != self.n_modes:
                raise ValueError(
                    f"modal_commands width {z_t.shape[1]} does not match n_modes={self.n_modes}."
                )

        # Push current probe onto ring buffer (index 0 = lag 0, index ell = lag ell)
        self._probe_ring.insert(0, p_t)
        if len(self._probe_ring) > self.L_max + 1:
            self._probe_ring.pop()

        w_sum = w_t.sum()
        if float(w_sum) <= 0.0:
            self._steps += 1
            return self

        w_norm = w_t / w_sum
        f_batch_mean = (f_t * w_norm[:, None, None]).sum(dim=0)  # (H, W)
        z_batch_mean = (z_t * w_norm[:, None]).sum(dim=0) if z_t is not None else None
        alpha_f = self.forget

        for ell, p_lag in enumerate(self._probe_ring):
            if p_lag.shape[0] != B:
                raise ValueError(
                    f"Batch size changed from {p_lag.shape[0]} to {B} without reset()."
                )
            w_old = alpha_f * self._W[ell]
            w_new = w_old + w_sum
            # Running weighted frame mean for variance reduction on H_obs
            mean_prev = self._mean_I[ell]
            mean_next = (w_old * mean_prev + w_sum * f_batch_mean) / w_new
            self._mean_I[ell] = mean_next
            self._W[ell] = w_new

            f_centered = f_t - mean_next.unsqueeze(0)  # (B, H, W)
            self._S_fp[ell] = alpha_f * self._S_fp[ell] + torch.einsum(
                "b,bp,bhw->phw", w_t, p_lag, f_centered
            )
            self._S_pp[ell] = alpha_f * self._S_pp[ell] + torch.einsum(
                "b,bp,bq->pq", w_t, p_lag, p_lag
            )

            if z_t is not None:
                wz_old = alpha_f * self._W_z[ell]
                wz_new = wz_old + w_sum
                mz_next = (wz_old * self._mean_z[ell] + w_sum * z_batch_mean) / wz_new
                self._mean_z[ell] = mz_next
                self._W_z[ell] = wz_new

                z_centered = z_t - mz_next.unsqueeze(0)  # (B, n_modes)
                self._S_zp[ell] = alpha_f * self._S_zp[ell] + torch.einsum(
                    "b,bm,bp->mp", w_t, z_centered, p_lag
                )

        self._steps += 1
        return self

    @torch.no_grad()
    def update_sequence(
        self,
        frames_seq: torch.Tensor,
        probes_seq: torch.Tensor,
        *,
        modal_commands_seq: torch.Tensor | None = None,
        weights_seq: torch.Tensor | None = None,
    ):
        """Ingest a full time-major sequence ``(T, [B,] H, W)``, ``(T, [B,] N_p)``,
        and optional ``modal_commands_seq`` ``(T, [B,] N_modes)``."""
        T = frames_seq.shape[0]
        if probes_seq.shape[0] != T:
            raise ValueError(f"Sequence length mismatch: frames T={T} vs probes T={probes_seq.shape[0]}")
        if modal_commands_seq is not None and modal_commands_seq.shape[0] != T:
            raise ValueError(
                f"Sequence length mismatch: frames T={T} vs modal_commands T={modal_commands_seq.shape[0]}"
            )
        for t in range(T):
            w_t = None if weights_seq is None else weights_seq[t]
            z_t = None if modal_commands_seq is None else modal_commands_seq[t]
            self.update(frames_seq[t], probes_seq[t], modal_commands=z_t, weights=w_t)
        return self

    def _normalize_by_probe_cov(self, raw_mat: torch.Tensor, ell: int) -> torch.Tensor:
        """Apply ``Sigma_p^{-1}`` along the leading ``n_probes`` axis of ``raw_mat`` ``(n_probes, K)``."""
        if self._probe_cov_inv is not None:
            return self._probe_cov_inv @ raw_mat
        if self._probe_var is not None:
            return raw_mat / self._probe_var.unsqueeze(-1)
        cov_p = self._S_pp[ell] / self._W[ell]
        # Solve on CPU if needed for MPS safety (tiny n_probes x n_probes matrix)
        cov_cpu = cov_p.detach().cpu() + 1e-12 * torch.eye(self.n_probes, dtype=self.dtype)
        rhs_cpu = raw_mat.detach().cpu()
        return torch.linalg.solve(cov_cpu, rhs_cpu).to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def estimate_modal_covariance(self) -> torch.Tensor | None:
        """Return estimated closed-loop modal command-probe covariance ``G_z``
        of shape ``(L_max + 1, n_modes, n_probes)``, or ``None`` if no
        ``modal_commands`` were passed to :meth:`update`."""
        if not self.has_modal_covariance:
            return None
        L_bins = self.L_max + 1
        G_z = torch.zeros(
            (L_bins, self.n_modes, self.n_probes), device=self.device, dtype=self.dtype
        )
        for ell in range(L_bins):
            w_z = float(self._W_z[ell].item())
            if w_z <= 0.0:
                continue
            # S_zp[ell] is (n_modes, n_probes); transpose to (n_probes, n_modes) to left-apply Sigma_p^{-1}
            raw_pm = (self._S_zp[ell] / self._W_z[ell]).T  # (n_probes, n_modes)
            G_z[ell] = self._normalize_by_probe_cov(raw_pm, ell).T
        return G_z

    @torch.no_grad()
    def estimate(self, *, return_G_z: bool = False):
        """Return estimated lag cross-correlation ``H_obs`` of shape
        ``(L_max + 1, n_probes, H_det, W_det)`` (or ``(H_obs, G_z)`` when
        ``return_G_z=True``)."""
        L_bins = self.L_max + 1
        H, W = self.frame_shape
        H_est = torch.zeros((L_bins, self.n_probes, H, W), device=self.device, dtype=self.dtype)
        for ell in range(L_bins):
            w_ell = float(self._W[ell].item())
            if w_ell <= 0.0:
                continue
            raw_flat = (self.command_sign / self._W[ell]) * self._S_fp[ell].reshape(self.n_probes, H * W)
            H_est[ell] = self._normalize_by_probe_cov(raw_flat, ell).reshape(self.n_probes, H, W)
        if return_G_z:
            return H_est, self.estimate_modal_covariance()
        return H_est


@dataclass
class VariationalFitResult:
    """Structured result returned by :meth:`DynamicTwinCalibrator.fit_stream_variational`."""

    losses: list[float]
    data_losses: list[float]
    kl_losses: list[float]
    schedule: DMEpochSchedule
    delay_model: DropStaleRTCDelay
    engine: MarkovZOHActuatorEngine
    m: torch.Tensor
    s: torch.Tensor
    r: torch.Tensor
    tau_hat: torch.Tensor
    mu_tau: float
    sigma_tau: float
    alpha: float
    tau_rise: torch.Tensor


@dataclass
class LagDemodFitResult:
    """Structured result returned by :meth:`DynamicTwinCalibrator.fit_lag_demodulated`
    and :meth:`DynamicTwinCalibrator.step_online`."""

    losses: list[float]
    schedule: DMEpochSchedule
    mu_z: float
    sigma_z_marginal: float
    sigma_z_innov: float
    sigma_z: float
    assumed_alpha: float
    mu_tau: float
    sigma_tau: float
    tau_rise: float
    optical_gains: torch.Tensor
    kernel: torch.Tensor
    reconstruction_matrix: torch.Tensor | None = None
    temporal_reconstructor: TemporalPOLReconstructor | None = None


class DynamicTwinCalibrator:
    """Dynamic digital-twin calibrator combining variational stream smoothing
    (Path A) and closed-loop SVD instrumental-variables lag demodulation (Path B).

    Parameters
    ----------
    wfs : AI4AO.TorchPropagator.WFS
        Differentiable wavefront sensor twin (e.g. :class:`PyramidWFS`,
        :class:`ZernikeWFS`, :class:`FocalPlaneWFS`).
    dm : AI4AO.DeformableMirror
        Differentiable deformable mirror twin.
    device : torch.device or str
        Compute device.
    ref_opd : float or torch.Tensor, optional
        Optional static reference OPD offset passed into WFS forward/iMat calls.
    ref_pupil : torch.Tensor, optional
        Optional pupil mask overriding ``wfs.pupil``.
    """

    DEFAULT_ACTIVE_PARAMS = (
        "rotationAngle",
        "shiftX",
        "shiftY",
        "radialScaling",
        "tangentialScaling",
        "anamorphosisAngle",
        "mechCoupling",
    )

    def __init__(self, wfs, dm, device, *, ref_opd=0.0, ref_pupil=None):
        self.wfs = wfs
        self.dm = dm
        self.device = torch.device(device)
        self.ref_opd = ref_opd
        self.ref_pupil = ref_pupil
        self._last_anchor_raw = None

    def _ref_pupil_batched(self, batch_size, dtype):
        if self.ref_pupil is None:
            return None
        p = self.ref_pupil.to(
            device=self.device,
            dtype=dtype if self.ref_pupil.is_floating_point() else None,
        )
        if p.ndim == 2:
            return p.unsqueeze(0)
        return p

    def _ref_opd_tensor(self, dtype):
        if torch.is_tensor(self.ref_opd):
            return self.ref_opd.to(device=self.device, dtype=dtype)
        return self.ref_opd

    def _wfs_rolling_active(self) -> bool:
        mode = getattr(self.wfs, "shutter_mode", "global")
        skew = getattr(self.wfs, "rolling_shutter_skew", 0.0)
        skew_val = float(skew.detach().abs().max().item()) if torch.is_tensor(skew) else abs(float(skew))
        return mode != "global" and skew_val > 0.0

    def _wfs_subexposure_active(self) -> bool:
        return self._wfs_rolling_active() or int(getattr(self.wfs, "subexposure_nodes", 1)) > 1

    @staticmethod
    def _epoch_bounds(T: int, K: int) -> list[tuple[int, int]]:
        bounds = []
        for k in range(K):
            start = (k * T) // K
            end = ((k + 1) * T) // K
            bounds.append((start, end))
        return bounds

    @staticmethod
    def _chunk_slices(epoch_bounds: list[tuple[int, int]], chunk_size: int) -> list[tuple[int, int, int]]:
        slices: list[tuple[int, int, int]] = []
        for k, (e_start, e_end) in enumerate(epoch_bounds):
            for c_start in range(e_start, e_end, chunk_size):
                c_end = min(c_start + chunk_size, e_end)
                if c_end > c_start:
                    slices.append((k, c_start, c_end))
        return slices

    def _unroll_actuator_stream(
        self,
        engine: MarkovZOHActuatorEngine,
        commands: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        schedule: DMEpochSchedule,
        epoch_bounds: list[tuple[int, int]],
        *,
        eff_d_exp: float,
        use_subexp: bool,
        bin_edges: torch.Tensor | None,
    ) -> torch.Tensor:
        """Unroll MarkovZOHActuatorEngine continuously across all T frames without detaching state."""
        has_epoch_tau = "tau_rise" in schedule.epoch_params
        if not has_epoch_tau:
            if use_subexp:
                a_sub = engine.subexposure_bin_means(
                    commands.unsqueeze(0),
                    arrivals=A.unsqueeze(0),
                    preemption=g.unsqueeze(0),
                    bin_edges=bin_edges,
                    reset_state=True,
                )
                return a_sub.squeeze(0)  # (T, Q, totalAct)
            out = engine.unroll(
                commands.unsqueeze(0),
                arrivals=A.unsqueeze(0),
                preemption=g.unsqueeze(0),
                d_exp=eff_d_exp,
                reset_state=True,
            )
            return out.a_exp_mean.squeeze(0)  # (T, totalAct)

        # Epoch-varying dynamic slots: stream seamlessly across epoch boundaries
        parts = []
        for k, (e_start, e_end) in enumerate(epoch_bounds):
            if e_end <= e_start:
                continue
            dyn = schedule.epoch_dynamics(k)
            tr_k = dyn.get("tau_rise", None)
            ca_k = dyn.get("creep_alpha", None)
            ct_k = dyn.get("creep_tau", None)
            if use_subexp:
                a_sub_k = engine.subexposure_bin_means(
                    commands[e_start:e_end].unsqueeze(0),
                    arrivals=A[e_start:e_end].unsqueeze(0),
                    preemption=g[e_start:e_end].unsqueeze(0),
                    bin_edges=bin_edges,
                    tau_rise=tr_k,
                    creep_alphas=ca_k,
                    creep_taus=ct_k,
                    reset_state=(k == 0),
                )
                parts.append(a_sub_k.squeeze(0))
            else:
                out_k = engine.unroll(
                    commands[e_start:e_end].unsqueeze(0),
                    arrivals=A[e_start:e_end].unsqueeze(0),
                    preemption=g[e_start:e_end].unsqueeze(0),
                    d_exp=eff_d_exp,
                    tau_rise=tr_k,
                    creep_alphas=ca_k,
                    creep_taus=ct_k,
                    reset_state=(k == 0),
                )
                parts.append(out_k.a_exp_mean.squeeze(0))
        return torch.cat(parts, dim=0)

    def _split_graph_variational_backward(
        self,
        commands: torch.Tensor,
        frames: torch.Tensor,
        *,
        schedule: DMEpochSchedule,
        delay_model: DropStaleRTCDelay,
        engine: MarkovZOHActuatorEngine,
        m: torch.Tensor,
        raw_s: torch.Tensor,
        raw_r: torch.Tensor,
        xi_samples: list[torch.Tensor],
        epoch_bounds: list[tuple[int, int]],
        chunk_slices: list[tuple[int, int, int]],
        eff_d_exp: float,
        use_subexp: bool,
        bin_edges: torch.Tensor | None,
        calibrated_noise: bool,
        eff_n_phot: float,
        eff_ron: float,
        sigma2_hom: float,
        pixel_var_eps: float,
        kl_weight: float,
        rw_weight: float,
        rw_weights,
        command_sign: float,
    ) -> tuple[float, float, float]:
        """Execute one Split-Graph Adjoint Chunking forward+backward step.

        Builds ``IF_k`` once per epoch (``<= K`` ``MakeZonalModes`` calls),
        unrolls ``MarkovZOHActuatorEngine`` continuously over all ``T`` frames
        without detaching state across chunks, backpropagates chunked detached
        optical adjoints to free 2-D WFS FFT graphs immediately, and runs a
        single outer ``.backward()`` contracting adjoints + KL + RW prior.

        Returns ``(data_loss_val, kl_loss_val, total_sq_err_val)``.
        """
        T = commands.shape[0]
        K = schedule.num_epochs
        dtype = commands.dtype
        n_mc = len(xi_samples)

        s = F.softplus(raw_s) + 1e-4
        r = 0.999 * torch.tanh(raw_r) if T > 1 else raw_r

        # Step 1a: Build K epoch influence functions ONCE (at most K MakeZonalModes calls)
        epoch_ifs = [schedule.build_epoch_if(k) for k in range(K)]
        if_grads = [torch.zeros_like(if_k) for if_k in epoch_ifs]

        # Step 1b: Continuous 1-D actuator unroll for each MC draw (no cross-chunk detach!)
        a_mc_list: list[torch.Tensor] = []
        a_grad_list: list[torch.Tensor] = []
        for xi in xi_samples:
            _, A, g = delay_model.sample_posterior(m, s, r, xi=xi, return_arrivals=True)
            a_all = self._unroll_actuator_stream(
                engine,
                commands,
                A,
                g,
                schedule,
                epoch_bounds,
                eff_d_exp=eff_d_exp,
                use_subexp=use_subexp,
                bin_edges=bin_edges,
            )
            a_mc_list.append(a_all)
            a_grad_list.append(torch.zeros_like(a_all))

        # Step 2: Chunked detached optical adjoint accumulation
        ref_opd = self._ref_opd_tensor(dtype)
        data_loss_val = 0.0
        total_sq_err_val = 0.0
        inv_nmc = 1.0 / float(n_mc)

        for a_all, a_grad_buf in zip(a_mc_list, a_grad_list):
            for k, c_start, c_end in chunk_slices:
                a_leaf = a_all[c_start:c_end].detach().requires_grad_(True)
                if_leaf = epoch_ifs[k].detach().requires_grad_(True)
                ref_pupil = self._ref_pupil_batched(c_end - c_start, dtype)

                if use_subexp:
                    opd_chunk = float(command_sign) * torch.einsum("tqc,chw->qthw", a_leaf, if_leaf)
                    if torch.is_tensor(ref_opd) or ref_opd != 0.0:
                        opd_chunk = opd_chunk + ref_opd
                    pred = self.wfs.forward_subexposures(
                        opd_chunk, pupil=ref_pupil, d_exp=eff_d_exp, bin_edges=bin_edges
                    )
                else:
                    opd_chunk = float(command_sign) * torch.einsum("tc,chw->thw", a_leaf, if_leaf)
                    if torch.is_tensor(ref_opd) or ref_opd != 0.0:
                        opd_chunk = opd_chunk + ref_opd
                    pred = self.wfs(opd_chunk, pupil=ref_pupil)

                obs = frames[c_start:c_end]
                diff = pred - obs
                with torch.no_grad():
                    total_sq_err_val += float(diff.detach().pow(2).sum().item())

                if calibrated_noise:
                    var = (
                        pred.clamp_min(pixel_var_eps) / eff_n_phot
                        + (eff_ron / eff_n_phot) ** 2
                    ).clamp_min(pixel_var_eps)
                    chunk_loss = (0.5 * inv_nmc) * (diff.pow(2) / var + torch.log(var)).sum()
                    chunk_log_val = float(chunk_loss.detach().item())
                else:
                    chunk_loss = (0.5 * inv_nmc / sigma2_hom) * diff.pow(2).sum()
                    chunk_log_val = float(chunk_loss.detach().item()) + (
                        0.5 * inv_nmc * float(diff.numel()) * math.log(sigma2_hom)
                    )

                g_a, g_if = torch.autograd.grad(chunk_loss, (a_leaf, if_leaf))
                a_grad_buf[c_start:c_end] = g_a.detach()
                if_grads[k] = if_grads[k] + g_if.detach()
                data_loss_val += chunk_log_val

        # Step 3: Single outer backward pass contracting adjoints + KL + RW prior
        kl_term = delay_model.kl_divergence(m, s, r)
        kl_loss_val = float(kl_term.detach().item())
        surrogate = float(kl_weight) * kl_term
        if float(rw_weight) > 0.0 and K > 1:
            surrogate = surrogate + float(rw_weight) * schedule.prior_loss(weights=rw_weights)
        for a_all, a_grad_buf in zip(a_mc_list, a_grad_list):
            surrogate = surrogate + (a_all * a_grad_buf).sum()
        for if_k, g_if_k in zip(epoch_ifs, if_grads):
            surrogate = surrogate + (if_k * g_if_k).sum()

        surrogate.backward()
        return data_loss_val, kl_loss_val, total_sq_err_val

    def fit_stream_variational(
        self,
        commands: torch.Tensor,
        frames: torch.Tensor,
        *,
        num_epochs: int = 1,
        active_params: Sequence[str] | None = None,
        epoch_times=None,
        per_actuator: bool = False,
        per_actuator_dynamics: bool = False,
        tau_min: float = 0.5,
        tau_max: float = 4.0,
        init_mu_tau: float = 1.0,
        init_alpha: float = 0.75,
        init_sigma_z: float = 0.3,
        init_tau_rise: float = 0.3,
        fit_tau_rise: bool = True,
        order: int = 1,
        init_omega_0: float = 2.0,
        init_zeta: float = 0.7,
        n_creep: int = 0,
        init_creep_alphas=None,
        init_creep_taus=None,
        preempt_sharpness: float = 30.0,
        d_exp: float | None = None,
        n_photons: float | None = None,
        ron: float | None = None,
        use_calibrated_noise: bool = False,
        noise_var: float | None = None,
        pixel_var_eps: float = 1e-12,
        chunk_size: int = 32,
        n_iter: int = 150,
        lr_dm: float = 1e-2,
        lr_temporal: float = 5e-2,
        kl_weight: float = 1.0,
        rw_weight: float = 1e-3,
        rw_weights=None,
        n_mc: int = 1,
        command_sign: float = 1.0,
        apply_last_epoch: bool = False,
        seed: int | None = None,
        callback=None,
    ) -> VariationalFitResult:
        """Fit epoch DM parameters, continuous-time ZOH dynamics, and stochastic
        AR(1) delay law on an unsettled, turbulence-free stream via Split-Graph
        Adjoint Chunked variational ELBO (Path A).

        Parameters
        ----------
        commands : torch.Tensor
            Zonal actuator command stream of shape ``(T, totalAct)``.
        frames : torch.Tensor
            Observed WFS frames of shape ``(T, H_det, W_det)``.
        num_epochs : int, optional
            Number of piecewise-constant DM epochs ``K >= 1`` (default ``1``).
        active_params : sequence of str, optional
            DM spatial (and optional dynamic, e.g. ``"tau_rise"``) parameters to
            optimize per epoch.
        epoch_times : sequence or torch.Tensor, optional
            Epoch center timestamps of length ``K``; defaults to frame-index
            centers of the ``K`` epochs.
        per_actuator : bool, optional
            Use per-actuator DM calibration slots when active (default ``False``).
        per_actuator_dynamics : bool, optional
            Use per-actuator rise times ``tau_rise`` (default ``False``).
        tau_min, tau_max : float, optional
            Hard dead-time floor (``> 0``) and upper delay bound in frames for
            :class:`DropStaleRTCDelay` (default ``0.5`` and ``4.0``).
        init_mu_tau, init_alpha, init_sigma_z : float, optional
            Initial AR(1) delay hyperparameters (mean delay in frames,
            persistence in ``(0, 1)``, latent innovation std ``> 0``).
        init_tau_rise : float, optional
            Initial 1st-order DM rise time in frames (default ``0.3``).
        fit_tau_rise : bool, optional
            Optimize actuator dynamics (``tau_rise`` / ``omega_0`` / ``zeta`` /
            Prony creep) alongside delay and DM parameters (default ``True``).
        order : int, optional
            Actuator dynamics order (``1`` or ``2``, default ``1``).
        init_omega_0, init_zeta : float, optional
            Initial 2nd-order resonance frequency (rad/frame) and damping ratio.
        n_creep : int, optional
            Number of Prony viscoelastic creep modes (default ``0``).
        init_creep_alphas, init_creep_taus : sequence, optional
            Optional initial Prony creep amplitudes and time constants (frames).
        preempt_sharpness : float, optional
            CACAO latest-frame-wins smooth preemption sharpness (default ``30.0``).
        d_exp : float, optional
            Exposure fraction in ``(0, 1]`` frames (defaults to ``self.wfs.d_exp``).
        n_photons : float, optional
            Photon count per frame for calibrated Poisson + read-out noise
            variance ELBO weighting. When supplied (or when
            ``use_calibrated_noise=True``), uses heteroscedastic variance
            :math:`\\hat{\\sigma}_t^2 = \\max(\\hat{I}_t, \\epsilon_I)/N_{\\text{phot}}
            + (\\sigma_{\\text{RON}}/N_{\\text{phot}})^2`.
        ron : float, optional
            Detector read-out noise in electrons (defaults to ``self.wfs.RON``
            when calibrated noise is enabled).
        use_calibrated_noise : bool, optional
            Enable Poisson + RON ELBO using ``self.wfs.Nphotons`` and
            ``self.wfs.RON`` even if ``n_photons`` is omitted (default ``False``).
        noise_var : float, optional
            Optional fixed homoscedastic pixel variance used when calibrated
            Poisson + RON weighting is disabled. When omitted, tracks the
            detached full-stream empirical residual variance across steps.
        pixel_var_eps : float, optional
            Positive variance clamp floor (default ``1e-12``).
        chunk_size : int, optional
            Chunk length ``L_c`` for detached WFS optical adjoint passes
            (default ``32``). Gradients are mathematically identical to
            unchunked full-stream backpropagation regardless of ``chunk_size``.
        n_iter : int, optional
            Number of Adam optimization steps (default ``150``).
        lr_dm, lr_temporal : float, optional
            Adam learning rates for DM epoch parameters vs temporal/variational
            parameters (defaults ``1e-2`` and ``5e-2``).
        kl_weight : float, optional
            Weight on exact tridiagonal Markov KL ``KL(q || p)`` (default ``1.0``).
        rw_weight : float, optional
            Weight on inter-epoch random-walk smoothness prior (default ``1e-3``).
        rw_weights : dict, optional
            Optional per-parameter weights for ``schedule.prior_loss``.
        n_mc : int, optional
            Number of reparameterized Monte Carlo delay samples per step
            (default ``1``).
        command_sign : float, optional
            Sign applied to DM OPD entering the WFS (default ``1.0``).
        apply_last_epoch : bool, optional
            If ``True``, copy the last epoch's fitted DM parameters onto
            ``self.dm`` upon completion (default ``False``).
        seed : int, optional
            Optional RNG seed for reproducible Monte Carlo sampling across
            devices (CPU/CUDA/MPS).
        callback : callable, optional
            Optional hook ``callback(step, total_loss, data_loss, kl_loss)``.

        Returns
        -------
        VariationalFitResult
        """
        if commands.ndim != 2:
            raise ValueError(f"commands must have shape (T, totalAct), got {tuple(commands.shape)}")
        if frames.ndim != 3:
            raise ValueError(f"frames must have shape (T, H_det, W_det), got {tuple(frames.shape)}")
        T, total_act = commands.shape
        if frames.shape[0] != T:
            raise ValueError(f"Frame count {frames.shape[0]} does not match command length {T}.")
        if total_act != int(self.dm.totalAct.item()):
            raise ValueError(
                f"commands width {total_act} does not match dm.totalAct={int(self.dm.totalAct.item())}."
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if n_mc < 1:
            raise ValueError(f"n_mc must be >= 1, got {n_mc}")
        if not (tau_min < init_mu_tau < tau_max):
            raise ValueError(
                f"init_mu_tau ({init_mu_tau}) must lie strictly inside (tau_min={tau_min}, tau_max={tau_max})."
            )

        dtype = self.dm._dtype
        cmd_t = commands.detach().to(device=self.device, dtype=dtype)
        frm_t = frames.detach().to(device=self.device, dtype=dtype)

        K = int(num_epochs)
        epoch_bounds = self._epoch_bounds(T, K)
        chunk_slices = self._chunk_slices(epoch_bounds, int(chunk_size))

        if epoch_times is None:
            epoch_times = [0.5 * (s_e + e_e - 1) for s_e, e_e in epoch_bounds]
        params_list = self.DEFAULT_ACTIVE_PARAMS if active_params is None else tuple(active_params)

        schedule = DMEpochSchedule(
            self.dm,
            num_epochs=K,
            active_params=params_list,
            epoch_times=epoch_times,
            per_actuator=per_actuator,
            per_actuator_dynamics=per_actuator_dynamics,
            init_tau_rise=init_tau_rise,
        )

        p0 = (float(init_mu_tau) - float(tau_min)) / (float(tau_max) - float(tau_min))
        init_mu_z = math.log(p0 / (1.0 - p0))

        delay_model = DropStaleRTCDelay(
            tau_min=float(tau_min),
            tau_max=float(tau_max),
            mu_z=init_mu_z,
            alpha=float(init_alpha),
            sigma_z=float(init_sigma_z),
            preempt_sharpness=float(preempt_sharpness),
            device=self.device,
            dtype=dtype,
        )

        eff_d_exp = float(getattr(self.wfs, "d_exp", 1.0)) if d_exp is None else float(d_exp)
        use_subexp = self._wfs_subexposure_active()
        bin_edges = None
        if use_subexp:
            q_eff = max(int(getattr(self.wfs, "subexposure_nodes", 1)), 2 if self._wfs_rolling_active() else 1)
            bin_edges = self.wfs.subexposure_bin_edges(
                Q=q_eff, d_exp=eff_d_exp, device=self.device, dtype=dtype
            )

        engine = MarkovZOHActuatorEngine(
            total_act=total_act,
            tau_rise=float(init_tau_rise),
            order=int(order),
            omega_0=float(init_omega_0),
            zeta=float(init_zeta),
            n_creep=int(n_creep),
            creep_alphas=init_creep_alphas,
            creep_taus=init_creep_taus,
            d_exp=eff_d_exp,
            per_actuator=per_actuator_dynamics,
            device=self.device,
            dtype=dtype,
        )

        # Tridiagonal Markov Gaussian variational parameters (m, s, r) initialized at prior
        m = torch.full((T,), init_mu_z, device=self.device, dtype=dtype, requires_grad=True)
        s0_init = float(init_sigma_z) / math.sqrt(max(1.0 - float(init_alpha) ** 2, 1e-6))
        s_init_vals = [max(s0_init - 1e-4, 1e-4)] + [max(float(init_sigma_z) - 1e-4, 1e-4)] * (T - 1)
        raw_s = torch.tensor(
            [_inv_softplus(v) for v in s_init_vals],
            device=self.device,
            dtype=dtype,
            requires_grad=True,
        )
        r_clamped = max(min(float(init_alpha) / 0.999, 0.999), -0.999)
        raw_r = torch.full(
            (max(T - 1, 0),),
            math.atanh(r_clamped),
            device=self.device,
            dtype=dtype,
            requires_grad=True,
        )

        # Optimizer parameter groups
        dm_opt_params = list(schedule.parameters())
        temporal_opt_params: list[torch.Tensor] = [m, raw_s]
        if T > 1:
            temporal_opt_params.append(raw_r)
        temporal_opt_params.extend(list(delay_model.parameters()))
        if fit_tau_rise and "tau_rise" not in schedule.epoch_params:
            temporal_opt_params.extend(list(engine.parameters()))
        else:
            for p in engine.parameters():
                p.requires_grad_(False)

        param_groups = []
        if dm_opt_params:
            param_groups.append({"params": dm_opt_params, "lr": float(lr_dm)})
        param_groups.append({"params": temporal_opt_params, "lr": float(lr_temporal)})
        opt = torch.optim.Adam(param_groups)

        calibrated_noise = (n_photons is not None) or bool(use_calibrated_noise)
        eff_n_phot = float(getattr(self.wfs, "Nphotons", 1e7)) if n_photons is None else float(n_photons)
        eff_ron = float(getattr(self.wfs, "RON", 0.0)) if ron is None else float(ron)
        if calibrated_noise and eff_n_phot <= 0.0:
            raise ValueError(f"n_photons must be > 0, got {eff_n_phot}")

        n_pix_total = float(T * frm_t.shape[1] * frm_t.shape[2])
        frames_var = float(frm_t.detach().var().item())
        hom_floor = max(float(pixel_var_eps), 1e-8 * max(frames_var, 1e-12))
        sigma2_hom = (
            max(float(noise_var), float(pixel_var_eps))
            if noise_var is not None
            else max(frames_var, hom_floor)
        )

        # CPU generator for deterministic cross-device (CPU/CUDA/MPS) MC sampling
        gen = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))

        wfs_prev_noise = self.wfs.useNoise
        wfs_was_training = self.wfs.training
        self.wfs.useNoise = False
        self.wfs.eval()

        losses: list[float] = []
        data_losses: list[float] = []
        kl_losses: list[float] = []

        try:
            for it in range(int(n_iter)):
                opt.zero_grad()

                xi_samples = []
                for _ in range(int(n_mc)):
                    if gen is not None:
                        xi_cpu = torch.randn((T,), generator=gen, dtype=dtype)
                        xi_samples.append(xi_cpu.to(device=self.device, dtype=dtype))
                    else:
                        xi_samples.append(torch.randn((T,), device=self.device, dtype=dtype))

                d_val, k_val, sq_err = self._split_graph_variational_backward(
                    cmd_t,
                    frm_t,
                    schedule=schedule,
                    delay_model=delay_model,
                    engine=engine,
                    m=m,
                    raw_s=raw_s,
                    raw_r=raw_r,
                    xi_samples=xi_samples,
                    epoch_bounds=epoch_bounds,
                    chunk_slices=chunk_slices,
                    eff_d_exp=eff_d_exp,
                    use_subexp=use_subexp,
                    bin_edges=bin_edges,
                    calibrated_noise=calibrated_noise,
                    eff_n_phot=eff_n_phot,
                    eff_ron=eff_ron,
                    sigma2_hom=sigma2_hom,
                    pixel_var_eps=float(pixel_var_eps),
                    kl_weight=float(kl_weight),
                    rw_weight=float(rw_weight),
                    rw_weights=rw_weights,
                    command_sign=float(command_sign),
                )

                opt.step()

                # Update homoscedastic variance estimate OUTSIDE the chunk loop (chunk-invariant)
                if not calibrated_noise and noise_var is None:
                    step_mse = sq_err / (float(n_mc) * n_pix_total)
                    sigma2_hom = max(0.5 * sigma2_hom + 0.5 * step_mse, hom_floor)

                tot_val = d_val + float(kl_weight) * k_val
                losses.append(tot_val)
                data_losses.append(d_val)
                kl_losses.append(k_val)
                if callback is not None:
                    callback(it, tot_val, d_val, k_val)
        finally:
            self.wfs.useNoise = wfs_prev_noise
            if wfs_was_training:
                self.wfs.train()

        if apply_last_epoch:
            schedule.apply_to_dm(K - 1)

        with torch.no_grad():
            s_final = (F.softplus(raw_s) + 1e-4).detach().clone()
            r_final = (0.999 * torch.tanh(raw_r)).detach().clone() if T > 1 else raw_r.detach().clone()
            tau_hat = delay_model.z_to_delay(m).detach().clone()
            mu_tau_t, sigma_tau_t = delay_moments_from_latent(
                delay_model.mu_z,
                delay_model.stationary_std,
                tau_max=delay_model.tau_max,
                tau_min=delay_model.tau_min,
            )
            tau_rise_out = (
                schedule.get_epoch_values("tau_rise").detach().clone()
                if "tau_rise" in schedule.epoch_params
                else engine.tau_rise.detach().clone()
            )

        return VariationalFitResult(
            losses=losses,
            data_losses=data_losses,
            kl_losses=kl_losses,
            schedule=schedule,
            delay_model=delay_model,
            engine=engine,
            m=m.detach().clone(),
            s=s_final,
            r=r_final,
            tau_hat=tau_hat,
            mu_tau=float(mu_tau_t.item()),
            sigma_tau=float(sigma_tau_t.item()),
            alpha=float(delay_model.alpha.detach().item()),
            tau_rise=tau_rise_out,
        )

    def _normalize_basis_matrix(self, mat: torch.Tensor, expected_cols: int, name: str, dtype) -> torch.Tensor:
        """Normalize an actuator basis matrix to shape ``(totalAct, expected_cols)``."""
        total_act = int(self.dm.totalAct.item())
        t = mat.to(device=self.device, dtype=dtype)
        if t.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(t.shape)}")
        if t.shape == (total_act, expected_cols):
            return t
        if t.shape == (expected_cols, total_act):
            return t.T
        raise ValueError(
            f"{name} must have shape ({total_act}, {expected_cols}) or ({expected_cols}, {total_act}), "
            f"got {tuple(t.shape)}"
        )

    def fit_lag_demodulated(
        self,
        H_obs,
        probe_modes: torch.Tensor,
        *,
        G_z: torch.Tensor | None = None,
        M2C: torch.Tensor | None = None,
        active_params: Sequence[str] | None = None,
        per_actuator: bool = False,
        tau_min: float = 0.0,
        tau_max: float = 4.0,
        init_mu_tau: float = 1.0,
        init_sigma_z: float = 0.25,
        init_tau_rise: float = 0.3,
        fit_tau_rise: bool = True,
        d_exp: float | None = None,
        row_lags: torch.Tensor | None = None,
        loop_step_offset: int = 0,
        fit_optical_gain: bool = True,
        assumed_alpha: float = 0.8,
        max_iv_rank: int = 48,
        batch_size: int = 30,
        n_iter: int = 120,
        lr_dm: float = 1e-2,
        lr_temporal: float = 5e-2,
        lr_gain: float = 5e-2,
        rw_weight: float = 0.0,
        anchor_raw: dict[str, torch.Tensor] | None = None,
        apply_to_dm: bool = True,
        callback=None,
    ) -> LagDemodFitResult:
        """Fit DM geometry, optical gains, fractional delay moments, and actuator
        rise time from closed-loop probe lag cross-correlations via SVD-reduced
        instrumental variables (Path B).

        Accepts either a :class:`ProbeLagAccumulator` (automatically extracting
        both ``H_obs`` and ``G_z`` when present) or raw ``H_obs`` tensor
        ``(L_max + 1, n_probes, H_det, W_det)`` with optional ``G_z``
        ``(L_max + 1, n_modes, n_probes)`` and modal basis ``M2C``
        ``(totalAct, n_modes)``.

        Forms the exact closed-loop effective actuator impulse response
        :math:`G_c(d) = \\delta_{d,0} P + M_{2C} G_z(d)`, compresses the
        stacked spatial basis ``[G_c(0), ..., G_c(L_max)]`` via detached
        truncated SVD (rank ``r <= min(totalAct, (L_max + 1)*n_probes, max_iv_rank)``),
        evaluates ``self.wfs.BuildInteractionMatrix`` on only the ``r`` basis
        modes (preserving autograd wrt ``IF_0``), reconstructs ``D_c(d)``, and
        convolves with the row-resolved expected ZOH + rolling-shutter lag
        kernel :math:`\\bar{h}(m, y)`.
        """
        if isinstance(H_obs, ProbeLagAccumulator):
            if G_z is None:
                G_z = H_obs.estimate_modal_covariance()
            H_obs = H_obs.estimate()

        if not torch.is_tensor(H_obs) or H_obs.ndim != 4:
            raise ValueError(
                f"H_obs must have shape (L_max + 1, n_probes, H_det, W_det), "
                f"got {tuple(H_obs.shape) if torch.is_tensor(H_obs) else type(H_obs).__name__}"
            )
        if not (0.0 <= tau_min < tau_max):
            raise ValueError(f"Expected 0 <= tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}")
        if not (tau_min < init_mu_tau < tau_max):
            raise ValueError(
                f"init_mu_tau ({init_mu_tau}) must lie strictly inside (tau_min={tau_min}, tau_max={tau_max})."
            )
        if not (0.0 <= assumed_alpha < 1.0):
            raise ValueError(f"assumed_alpha must lie in [0, 1), got {assumed_alpha}")
        if max_iv_rank < 1:
            raise ValueError(f"max_iv_rank must be >= 1, got {max_iv_rank}")

        dtype = self.dm._dtype
        H_t = H_obs.detach().to(device=self.device, dtype=dtype)
        L_bins, n_probes, H_det, W_det = H_t.shape
        L_max = L_bins - 1
        total_act = int(self.dm.totalAct.item())

        P = self._normalize_basis_matrix(probe_modes, n_probes, "probe_modes", dtype)  # (totalAct, n_probes)

        # Build closed-loop effective actuator impulse response G_c: (L_bins, totalAct, n_probes)
        if G_z is not None:
            G_z_t = G_z.detach().to(device=self.device, dtype=dtype)
            if G_z_t.ndim != 3 or G_z_t.shape[0] != L_bins or G_z_t.shape[2] != n_probes:
                raise ValueError(
                    f"G_z must have shape ({L_bins}, n_modes, {n_probes}), got {tuple(G_z_t.shape)}"
                )
            n_modes = G_z_t.shape[1]
            if M2C is None:
                if n_modes == n_probes:
                    M2C_t = P
                else:
                    raise ValueError(
                        f"M2C must be provided when G_z has n_modes={n_modes} != n_probes={n_probes}."
                    )
            else:
                M2C_t = self._normalize_basis_matrix(M2C, n_modes, "M2C", dtype)
            G_c = torch.einsum("am,dmp->dap", M2C_t, G_z_t)
            G_c[0] = G_c[0] + P
        else:
            G_c = torch.zeros((L_bins, total_act, n_probes), device=self.device, dtype=dtype)
            G_c[0] = P

        # Detached truncated SVD spatial basis compression on CPU (MPS-safe, float64-exact)
        G_stack_cpu = G_c.permute(1, 0, 2).reshape(total_act, L_bins * n_probes).detach().cpu()
        U_cpu, S_cpu, Vh_cpu = torch.linalg.svd(G_stack_cpu, full_matrices=False)
        max_r = min(int(U_cpu.shape[1]), int(max_iv_rank))
        if S_cpu.numel() > 0 and float(S_cpu[0]) > 0.0:
            sig_r = int((S_cpu > 1e-12 * S_cpu[0]).sum().item())
            r_iv = max(1, min(max_r, sig_r))
        else:
            r_iv = max(1, max_r)
        U_r = U_cpu[:, :r_iv].to(device=self.device, dtype=dtype)  # (totalAct, r_iv)
        C_r = (
            (S_cpu[:r_iv].unsqueeze(-1) * Vh_cpu[:r_iv, :])
            .reshape(r_iv, L_bins, n_probes)
            .to(device=self.device, dtype=dtype)
        )  # (r_iv, L_bins, n_probes)

        # Row-resolved rolling-shutter lags (auto-inferred from self.wfs when active)
        eff_d_exp = float(getattr(self.wfs, "d_exp", 1.0)) if d_exp is None else float(d_exp)
        if row_lags is not None:
            eff_row_lags = (
                row_lags.detach().to(device=self.device, dtype=dtype).reshape(-1)
                if torch.is_tensor(row_lags)
                else torch.tensor(row_lags, device=self.device, dtype=dtype).reshape(-1)
            )
        elif self._wfs_rolling_active():
            eff_row_lags = self.wfs.row_skew_lags(
                H_det=H_det, device=self.device, dtype=dtype
            ).detach()
        else:
            eff_row_lags = None

        params_list = self.DEFAULT_ACTIVE_PARAMS if active_params is None else tuple(active_params)
        schedule = DMEpochSchedule(
            self.dm,
            num_epochs=1,
            active_params=params_list,
            per_actuator=per_actuator,
        )

        p0 = (float(init_mu_tau) - float(tau_min)) / (float(tau_max) - float(tau_min))
        mu_z = torch.tensor(math.log(p0 / (1.0 - p0)), device=self.device, dtype=dtype, requires_grad=True)
        raw_sigma_z = torch.tensor(
            _inv_softplus(max(float(init_sigma_z) - 1e-4, 1e-4)),
            device=self.device,
            dtype=dtype,
            requires_grad=True,
        )
        if fit_tau_rise:
            raw_tau_rise = torch.tensor(
                _inv_softplus(max(float(init_tau_rise), 1e-4)),
                device=self.device,
                dtype=dtype,
                requires_grad=True,
            )
        else:
            raw_tau_rise = None
            fixed_tau_rise = torch.tensor(float(init_tau_rise), device=self.device, dtype=dtype)

        if fit_optical_gain:
            log_gains = torch.zeros(n_probes, device=self.device, dtype=dtype, requires_grad=True)
        else:
            log_gains = None

        param_groups = []
        dm_params_list = list(schedule.parameters())
        if dm_params_list:
            param_groups.append({"params": dm_params_list, "lr": float(lr_dm)})
        temp_params = [mu_z, raw_sigma_z]
        if raw_tau_rise is not None:
            temp_params.append(raw_tau_rise)
        param_groups.append({"params": temp_params, "lr": float(lr_temporal)})
        if log_gains is not None:
            param_groups.append({"params": [log_gains], "lr": float(lr_gain)})
        opt = torch.optim.Adam(param_groups)

        # Normalize loss scale by H_obs energy so Adam step sizes are independent of WFS flux units
        h_scale = float(H_t.pow(2).mean().clamp_min(1e-18).item())
        ref_opd = self._ref_opd_tensor(dtype)
        ref_pupil = self._ref_pupil_batched(r_iv, dtype)

        wfs_prev_noise = self.wfs.useNoise
        wfs_was_training = self.wfs.training
        self.wfs.useNoise = False
        self.wfs.eval()

        losses: list[float] = []
        try:
            for it in range(int(n_iter)):
                opt.zero_grad()

                IF_0 = schedule.build_epoch_if(0)  # (totalAct, Nres, Nres)
                basis_opds = torch.einsum("cr,chw->rhw", U_r, IF_0)  # (r_iv, Nres, Nres)
                self.wfs.BuildInteractionMatrix(
                    basis_opds,
                    pupil=ref_pupil,
                    batch_size=batch_size,
                    opdOffset=ref_opd,
                )
                iMat_basis = self.wfs.iMat.reshape(r_iv, H_det, W_det)  # safe even when r_iv == 1
                D_c = torch.einsum("rdp,rhw->dphw", C_r, iMat_basis)  # (L_bins, n_probes, H_det, W_det)

                sig_z_marg = F.softplus(raw_sigma_z) + 1e-4
                tau_rise_t = F.softplus(raw_tau_rise) if raw_tau_rise is not None else fixed_tau_rise
                h_bar = expected_lag_kernel(
                    mu_z,
                    sig_z_marg,
                    tau_rise_t,
                    tau_min=float(tau_min),
                    tau_max=float(tau_max),
                    L_max=L_max,
                    d_exp=eff_d_exp,
                    loop_step_offset=int(loop_step_offset),
                    row_lags=eff_row_lags,
                )
                if eff_row_lags is None:
                    h_bcast = h_bar.view(L_bins, 1, 1, 1)
                else:
                    h_bcast = h_bar.unsqueeze(1)  # (L_bins, 1, H_det, 1)

                # Causal lag convolution: H_pred[ell] = sum_{m=0}^{ell} h_bar[m] * D_c[ell - m]
                H_slices = []
                for ell in range(L_bins):
                    d_rev = torch.flip(D_c[: ell + 1], dims=(0,))
                    H_slices.append((h_bcast[: ell + 1] * d_rev).sum(dim=0))
                H_pred = torch.stack(H_slices, dim=0)  # (L_bins, n_probes, H_det, W_det)

                if log_gains is not None:
                    H_pred = torch.exp(log_gains).view(1, n_probes, 1, 1) * H_pred

                loss = (H_pred - H_t).pow(2).mean() / h_scale
                if float(rw_weight) > 0.0 and anchor_raw is not None:
                    reg = torch.zeros((), device=self.device, dtype=dtype)
                    for name, param in schedule.epoch_params.items():
                        if name in anchor_raw:
                            anc = anchor_raw[name].to(device=self.device, dtype=dtype)
                            reg = reg + (param[0] - anc).pow(2).sum()
                    loss = loss + float(rw_weight) * reg

                loss.backward()
                opt.step()
                loss_val = float(loss.detach().item())
                losses.append(loss_val)
                if callback is not None:
                    callback(it, loss_val)
        finally:
            self.wfs.useNoise = wfs_prev_noise
            if wfs_was_training:
                self.wfs.train()

        if apply_to_dm:
            schedule.apply_to_dm(0)

        with torch.no_grad():
            sig_z_marg_final = F.softplus(raw_sigma_z) + 1e-4
            sig_z_innov_final = sig_z_marg_final * math.sqrt(max(1.0 - float(assumed_alpha) ** 2, 1e-12))
            tau_rise_final = F.softplus(raw_tau_rise) if raw_tau_rise is not None else fixed_tau_rise
            mu_tau_t, sigma_tau_t = delay_moments_from_latent(
                mu_z, sig_z_marg_final, tau_max=float(tau_max), tau_min=float(tau_min)
            )
            kernel_final = expected_lag_kernel(
                mu_z,
                sig_z_marg_final,
                tau_rise_final,
                tau_min=float(tau_min),
                tau_max=float(tau_max),
                L_max=L_max,
                d_exp=eff_d_exp,
                loop_step_offset=int(loop_step_offset),
                row_lags=eff_row_lags,
            )
            gains_final = (
                torch.exp(log_gains)
                if log_gains is not None
                else torch.ones(n_probes, device=self.device, dtype=dtype)
            )

        sig_innov_f = float(sig_z_innov_final.item())
        return LagDemodFitResult(
            losses=losses,
            schedule=schedule,
            mu_z=float(mu_z.item()),
            sigma_z_marginal=float(sig_z_marg_final.item()),
            sigma_z_innov=sig_innov_f,
            sigma_z=sig_innov_f,
            assumed_alpha=float(assumed_alpha),
            mu_tau=float(mu_tau_t.item()),
            sigma_tau=float(sigma_tau_t.item()),
            tau_rise=float(tau_rise_final.item()),
            optical_gains=gains_final.detach().clone(),
            kernel=kernel_final.detach().clone(),
        )

    def rebuild_reconstruction_matrix(
        self,
        M2C,
        *,
        batch_size: int = 30,
        enable_grad: bool = False,
        schedule: DMEpochSchedule | None = None,
        epoch: int = 0,
    ):
        """Rebuild ``wfs.reconstructionMatrix`` of shape ``(Ndet * Ndet, nModes)``.

        When ``enable_grad=True``, builds the DM modes, interaction matrix, and
        pseudoinverse ``torch.linalg.pinv`` on the active autograd graph so
        gradients flow cleanly from downstream reconstructor losses back to DM
        parameters. When ``enable_grad=False`` (default), runs under
        ``torch.no_grad()`` for fast online RTC hot-swapping.
        """
        dtype = self.dm._dtype
        M2C_t = M2C.to(device=self.device, dtype=dtype)
        ref_pupil = self._ref_pupil_batched(M2C_t.shape[1], dtype)
        ref_opd = self._ref_opd_tensor(dtype)

        wfs_prev_noise = self.wfs.useNoise
        wfs_was_training = self.wfs.training
        self.wfs.useNoise = False
        if not enable_grad:
            self.wfs.eval()

        ctx = torch.enable_grad() if enable_grad else torch.no_grad()
        try:
            with ctx:
                if schedule is not None:
                    if enable_grad:
                        IF_k = schedule.build_epoch_if(epoch)
                        modes = torch.einsum("mc,cwh->mwh", M2C_t.T, IF_k)
                    else:
                        schedule.apply_to_dm(epoch)
                        modes = self.dm(M2C_t.T)
                else:
                    if enable_grad:
                        self.dm.MakeZonalModes()
                        modes = self.dm.GetDMShape(M2C_t.T)
                    else:
                        modes = self.dm(M2C_t.T)

                self.wfs.BuildReferenceIntensity(opdOffset=ref_opd, pupil=ref_pupil)
                self.wfs.BuildReconstructionMatrix(
                    modes,
                    pupil=ref_pupil,
                    batch_size=batch_size,
                    opdOffset=ref_opd,
                )
        finally:
            self.wfs.useNoise = wfs_prev_noise
            if wfs_was_training and not enable_grad:
                self.wfs.train()

        return self.wfs.reconstructionMatrix

    def step_online(
        self,
        H_or_accumulator,
        probe_modes,
        M2C,
        *,
        G_z: torch.Tensor | None = None,
        reset_accumulator: bool = False,
        batch_size: int = 30,
        reconstructor: TemporalPOLReconstructor | None = None,
        build_temporal_reconstructor: bool = False,
        pol_history: torch.Tensor | None = None,
        gamma_sg: float | None = 0.80,
        g_range: tuple[float, float] = (0.7, 1.35),
        tau_rise_range: tuple[float, float] | None = None,
        delta_tau: float = 0.25,
        stage1_iters: int = 60,
        wind_rank: int = 4,
        n_vib: int = 0,
        use_raw_frames: bool = True,
        **fit_kwargs,
    ) -> LagDemodFitResult:
        """Run one online closed-loop calibration epoch and hot-swap ``R_k``
        (and optionally refresh a :class:`TemporalPOLReconstructor` via Stage 1
        Small-Gain :math:`\\mathcal{H}_\\infty` synthesis).

        Reads ``H_obs`` (and ``G_z`` when recorded) from a
        :class:`ProbeLagAccumulator` (or accepts tensors directly), runs
        :meth:`fit_lag_demodulated` anchored to the previous epoch's fitted DM
        state, syncs the updated DM parameters onto ``self.dm``, rebuilds
        ``self.wfs.reconstructionMatrix`` online, and when ``reconstructor`` is
        supplied (or ``build_temporal_reconstructor=True``), refreshes
        ``R_spatial``, ``G_modal``, shadow ZOH dynamics, and Small-Gain-certified
        predictor parameters.
        """
        if isinstance(H_or_accumulator, ProbeLagAccumulator):
            H_obs = H_or_accumulator.estimate()
            if G_z is None:
                G_z = H_or_accumulator.estimate_modal_covariance()
            acc = H_or_accumulator
        else:
            H_obs = H_or_accumulator
            acc = None

        fit_kwargs.setdefault("anchor_raw", self._last_anchor_raw)
        fit_kwargs["apply_to_dm"] = True
        fit_kwargs.setdefault("batch_size", batch_size)
        fit_kwargs.setdefault("M2C", M2C)

        result = self.fit_lag_demodulated(H_obs, probe_modes, G_z=G_z, **fit_kwargs)
        self._last_anchor_raw = {
            name: param[0].detach().clone()
            for name, param in result.schedule.epoch_params.items()
        }
        result.reconstruction_matrix = self.rebuild_reconstruction_matrix(
            M2C, batch_size=batch_size, enable_grad=False
        )

        if reconstructor is not None or build_temporal_reconstructor:
            dtype = self.dm._dtype
            R_spatial_new = result.reconstruction_matrix.T.detach().to(device=self.device, dtype=dtype)
            ref_sig = (
                self.wfs.reference_intensity.detach().to(device=self.device, dtype=dtype).reshape(-1)
                if use_raw_frames and getattr(self.wfs, "reference_intensity", None) is not None
                else None
            )
            mean_lag = 0.0
            if self._wfs_rolling_active():
                mean_lag = float(
                    self.wfs.row_skew_lags(device=self.device, dtype=dtype).mean().item()
                )
            eff_d_exp = float(getattr(self.wfs, "d_exp", 1.0))

            if reconstructor is None:
                reconstructor = TemporalPOLReconstructor(
                    R_spatial_new,
                    ref_signal=ref_sig,
                    delay_frames=result.mu_tau,
                    tau_rise=result.tau_rise,
                    d_exp=eff_d_exp,
                    mean_row_lag=mean_lag,
                    wind_rank=wind_rank,
                    n_vib=n_vib,
                    gamma_sg=gamma_sg,
                    device=self.device,
                    dtype=dtype,
                )
                reconstructor.update_twin_calibration(
                    R_spatial_new,
                    ref_signal=ref_sig,
                    delay_frames=result.mu_tau,
                    tau_rise=result.tau_rise,
                    d_exp=eff_d_exp,
                    mean_row_lag=mean_lag,
                    optical_gains=result.optical_gains,
                )
            else:
                reconstructor.update_twin_calibration(
                    R_spatial_new,
                    ref_signal=ref_sig,
                    delay_frames=result.mu_tau,
                    tau_rise=result.tau_rise,
                    d_exp=eff_d_exp,
                    mean_row_lag=mean_lag,
                    optical_gains=result.optical_gains,
                )

            reconstructor.fit_stage1(
                z_pol_seq=pol_history,
                gamma_sg=gamma_sg,
                g_range=g_range,
                tau_rise_range=tau_rise_range,
                delta_tau=delta_tau,
                n_iter=stage1_iters,
            )
            result.temporal_reconstructor = reconstructor

        if reset_accumulator and acc is not None:
            acc.reset()
        return result


__all__ = [
    "delay_moments_from_latent",
    "expected_lag_kernel",
    "cancel_probe_pol",
    "ProbeLagAccumulator",
    "VariationalFitResult",
    "LagDemodFitResult",
    "DynamicTwinCalibrator",
]
