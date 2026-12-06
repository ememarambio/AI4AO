"""Dynamic digital-twin calibration under fractional/stochastic delays and DM drift.

Provides two complementary calibration engines inside
:class:`DynamicTwinCalibrator`:

- **Path A** (:meth:`DynamicTwinCalibrator.fit_stream_variational`): chunked
  variational ELBO smoothing on unsettled, turbulence-free command/frame
  streams, jointly recovering per-frame fractional delays, stationary AR(1)
  delay law ``(mu_tau, alpha, sigma_tau)``, actuator settling ``beta``, and
  epoch-scheduled DM parameters without posterior variance collapse.
- **Path B** (:class:`ProbeLagAccumulator`,
  :meth:`DynamicTwinCalibrator.fit_lag_demodulated`,
  :meth:`DynamicTwinCalibrator.step_online`): constant-memory streaming
  lag-resolved probe cross-correlation under closed-loop atmospheric turbulence,
  9-node Gauss-Hermite expected lag kernel fitting (:func:`expected_lag_kernel`),
  and online linear reconstructor refresh
  (:meth:`DynamicTwinCalibrator.rebuild_reconstruction_matrix`).
"""

from dataclasses import dataclass
import math

import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]

from .Temporal import (
    DMEpochSchedule,
    DMSettlingFilter,
    DifferentiableDelayLine,
    MeanRevertingDelay,
    _inv_softplus,
    catmull_rom_weights,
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
    return nodes, weights


def delay_moments_from_latent(mu_z, sigma_z, tau_max: float):
    """Expected delay ``(mu_tau, sigma_tau)`` in frames for ``tau = tau_max * sigmoid(z)``,
    ``z ~ N(mu_z, sigma_z**2)``, via 9-node Gauss-Hermite quadrature.

    Parameters
    ----------
    mu_z : float or torch.Tensor
        Latent Gaussian mean.
    sigma_z : float or torch.Tensor
        Latent Gaussian standard deviation (``>= 0``).
    tau_max : float
        Upper delay bound in frames.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(mu_tau, sigma_tau)`` in frames, differentiable with respect to
        ``(mu_z, sigma_z)``.
    """
    mu_t = mu_z if torch.is_tensor(mu_z) else torch.as_tensor(mu_z, dtype=torch.get_default_dtype())
    sig_t = (
        sigma_z.to(device=mu_t.device, dtype=mu_t.dtype)
        if torch.is_tensor(sigma_z)
        else torch.as_tensor(sigma_z, device=mu_t.device, dtype=mu_t.dtype)
    )
    nodes, weights = _gh9_nodes_weights(mu_t.device, mu_t.dtype)
    z_q = mu_t + math.sqrt(2.0) * sig_t * nodes
    tau_q = float(tau_max) * torch.sigmoid(z_q)
    mean_tau = (weights * tau_q).sum()
    var_tau = (weights * (tau_q - mean_tau).pow(2)).sum()
    std_tau = torch.sqrt(var_tau.clamp_min(1e-18))
    return mean_tau, std_tau


def expected_lag_kernel(
    mu_z,
    sigma_z,
    beta,
    tau_max: float,
    L_max: int,
    *,
    loop_step_offset: int = 0,
):
    """Deterministic 9-node Gauss-Hermite expected temporal lag kernel.

    Convolves the 4-tap Catmull-Rom delay weights :math:`w(\\tau(z))` with the
    causal 1st-order DM settling impulse response
    :math:`\\psi_\\beta(r) = \\beta (1 - \\beta)^r` (:math:`r = 0, \\dots, L_{\\max}`)
    and integrates over :math:`z \\sim \\mathcal{N}(\\mu_z, \\sigma_z^2)` using
    9-node Gauss-Hermite quadrature:

    .. math::

        \\bar{h}(\\ell) = \\sum_{q=1}^9 \\omega_q \\sum_{r=0}^{\\ell}
        \\psi_\\beta(r)\\, w_{\\text{tap}}(\\ell - r;\\, \\tau(\\mu_z + \\sqrt{2}\\sigma_z \\xi_q)).

    When ``loop_step_offset > 0`` (e.g. ``1`` for standard AO closed loops where
    a command computed after frame ``t`` first acts on frame ``t + 1``), the
    kernel is shifted right by ``loop_step_offset`` zero-padded frames and
    truncated to length ``L_max + 1``.

    Parameters
    ----------
    mu_z : float or torch.Tensor
        Latent delay mean.
    sigma_z : float or torch.Tensor
        Latent delay marginal standard deviation (``>= 0``).
    beta : float or torch.Tensor or None
        1st-order settling rate in ``(0, 1]``. ``None`` uses the instantaneous
        limit ``beta = 1.0``.
    tau_max : float
        Upper delay bound in frames (``> 0``).
    L_max : int
        Maximum lag index (output has length ``L_max + 1`` for lags ``0..L_max``).
    loop_step_offset : int, optional
        Integer frame offset between command issuance and first observable
        detector frame (default ``0``).

    Returns
    -------
    torch.Tensor
        Expected impulse-response weights of shape ``(L_max + 1,)``.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.DynamicTwinCalibrator import expected_lag_kernel
    >>> h = expected_lag_kernel(0.0, 1e-4, 1.0, tau_max=4.0, L_max=4)
    >>> [round(v, 4) + 0.0 for v in h.tolist()]
    [0.0, 0.0, 1.0, 0.0, 0.0]
    """
    if L_max < 0:
        raise ValueError(f"L_max must be >= 0, got {L_max}")
    if loop_step_offset < 0:
        raise ValueError(f"loop_step_offset must be >= 0, got {loop_step_offset}")
    if tau_max <= 0:
        raise ValueError(f"tau_max must be > 0, got {tau_max}")

    mu_t = mu_z if torch.is_tensor(mu_z) else torch.as_tensor(mu_z, dtype=torch.get_default_dtype())
    device, dtype = mu_t.device, mu_t.dtype
    sig_t = (
        sigma_z.to(device=device, dtype=dtype)
        if torch.is_tensor(sigma_z)
        else torch.as_tensor(sigma_z, device=device, dtype=dtype)
    )

    L_bins = int(L_max) + 1
    nodes, omega = _gh9_nodes_weights(device, dtype)
    z_q = mu_t + math.sqrt(2.0) * sig_t * nodes  # (9,)
    tau_q = float(tau_max) * torch.sigmoid(z_q)  # (9,)

    # Buffer size large enough to hold all 4 Catmull-Rom taps for any tau < tau_max
    D_buf = max(L_bins, int(math.ceil(float(tau_max))) + 2)
    k = torch.floor(tau_q.detach()).long().clamp(0, D_buf - 2)
    u = tau_q - k.to(dtype)
    w4 = catmull_rom_weights(u)  # (9, 4)

    idx = torch.stack(
        (
            (k - 1).clamp(min=0),
            k,
            (k + 1).clamp(max=D_buf - 1),
            (k + 2).clamp(max=D_buf - 1),
        ),
        dim=-1,
    )  # (9, 4)

    W_q = torch.zeros((nodes.shape[0], D_buf), device=device, dtype=dtype).scatter_add(
        dim=1, index=idx, src=w4
    )
    w_avg = (omega.unsqueeze(-1) * W_q[:, :L_bins]).sum(dim=0)  # (L_bins,)

    # Causal settling impulse response psi(r) = beta * (1 - beta)^r
    if beta is None:
        h_conv = w_avg
    else:
        b = (
            beta.to(device=device, dtype=dtype).reshape(())
            if torch.is_tensor(beta)
            else torch.as_tensor(beta, device=device, dtype=dtype).reshape(())
        )
        one_minus_b = 1.0 - b
        powers = [torch.ones((), device=device, dtype=dtype)]
        for _ in range(1, L_bins):
            powers.append(powers[-1] * one_minus_b)
        psi = b * torch.stack(powers, dim=0)  # (L_bins,)

        # Exact causal discrete convolution h_conv[ell] = sum_{r=0}^ell psi[r] * w_avg[ell - r]
        conv_terms = []
        for ell in range(L_bins):
            w_rev = torch.flip(w_avg[: ell + 1], dims=(0,))
            conv_terms.append((psi[: ell + 1] * w_rev).sum())
        h_conv = torch.stack(conv_terms, dim=0)

    if loop_step_offset == 0:
        return h_conv
    if loop_step_offset >= L_bins:
        return torch.zeros(L_bins, device=device, dtype=dtype)
    pad = torch.zeros(loop_step_offset, device=device, dtype=dtype)
    return torch.cat((pad, h_conv[: L_bins - loop_step_offset]), dim=0)


class ProbeLagAccumulator:
    """Constant-memory streaming lag-resolved probe cross-correlation accumulator.

    Accumulates empirical lagged WFS responses to zero-mean white dither probes
    :math:`p_t` in :math:`O(L_{\\max} \\cdot N_p \\cdot N_{\\text{det}}^2)`
    memory without storing past detector frames:

    .. math::

        H(\\ell) = \\text{command\\_sign} \\cdot \\frac{1}{W_\\ell}
        \\sum_t w_t (I_t - \\bar{I}_\\ell)\\, p_{t - \\ell}^\\top \\Sigma_p^{-1},
        \\qquad \\ell = 0, \\dots, L_{\\max},

    returning a tensor of shape ``(L_max + 1, nProbes, Ndet, Ndet)``. The
    default ``command_sign = -1.0`` matches closed-loop AO residual subtraction
    (``residual_opd = opd_atmos - opd_dm``) so positive probes yield positive
    ``H(ell)`` aligned with ``wfs.BuildInteractionMatrix(dm(P.T))``.

    Parameters
    ----------
    L_max : int
        Maximum lag index in frames (accumulates lags ``0..L_max``).
    n_probes : int
        Number of probe modes ``N_p``.
    frame_shape : tuple[int, int]
        Detector frame shape ``(Ndet, Ndet)``.
    probe_std : float or torch.Tensor, optional
        Probe standard deviation(s) (scalar or ``(n_probes,)``, default ``1.0``).
    forgetting : float, optional
        Exponential forgetting factor ``gamma`` in ``(0, 1]`` (``1.0`` for
        exact unweighted average over all updates, default ``1.0``).
    command_sign : float, optional
        Sign relating probe addition to WFS residual OPD (``-1.0`` for closed
        loop ``atmos - dm``, ``+1.0`` for open-loop ``+dm``, default ``-1.0``).
    device : str or torch.device, optional
        Tensor device (defaults to ``"cpu"``).
    dtype : torch.dtype, optional
        Accumulation dtype (defaults to ``torch.get_default_dtype()``).

    Examples
    --------
    >>> import torch
    >>> from AI4AO.DynamicTwinCalibrator import ProbeLagAccumulator
    >>> acc = ProbeLagAccumulator(L_max=3, n_probes=2, frame_shape=(4, 4), command_sign=1.0)
    >>> acc.update(torch.zeros(1, 4, 4), torch.ones(1, 2))
    >>> acc.estimate().shape
    torch.Size([4, 2, 4, 4])
    """

    def __init__(
        self,
        L_max: int,
        n_probes: int,
        frame_shape,
        *,
        probe_std=1.0,
        forgetting: float = 1.0,
        command_sign: float = -1.0,
        device=None,
        dtype=None,
    ):
        if L_max < 0:
            raise ValueError(f"L_max must be >= 0, got {L_max}")
        if n_probes < 1:
            raise ValueError(f"n_probes must be >= 1, got {n_probes}")
        if not (0.0 < forgetting <= 1.0):
            raise ValueError(f"forgetting must lie in (0, 1], got {forgetting}")

        self.L_max = int(L_max)
        self.n_probes = int(n_probes)
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        self.forgetting = float(forgetting)
        self.command_sign = float(command_sign)
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = torch.get_default_dtype() if dtype is None else dtype

        std_t = torch.as_tensor(probe_std, device=self.device, dtype=self.dtype)
        if std_t.ndim == 0:
            std_t = std_t.expand(self.n_probes).clone()
        elif std_t.shape != (self.n_probes,):
            raise ValueError(
                f"probe_std must be scalar or shape ({self.n_probes},), got {tuple(std_t.shape)}"
            )
        if torch.any(std_t <= 0):
            raise ValueError("probe_std must be strictly positive.")
        self.inv_var = 1.0 / std_t.pow(2)  # (n_probes,)

        self.reset()

    def reset(self):
        """Clear all accumulated cross-correlation statistics and probe history."""
        L_bins = self.L_max + 1
        H_det, W_det = self.frame_shape
        self.cross_sum = torch.zeros(
            (L_bins, self.n_probes, H_det, W_det), device=self.device, dtype=self.dtype
        )
        self.frame_sum = torch.zeros(
            (L_bins, H_det, W_det), device=self.device, dtype=self.dtype
        )
        self.probe_sum = torch.zeros(
            (L_bins, self.n_probes), device=self.device, dtype=self.dtype
        )
        self.lag_weight = torch.zeros((L_bins,), device=self.device, dtype=self.dtype)
        self._probe_fifo = None  # lazily sized (L_bins, B, n_probes)
        self._steps_seen = 0
        return self

    @torch.no_grad()
    def update(self, frames, probes):
        """Stream one frame (or batch of frames) and current probe vector(s).

        Parameters
        ----------
        frames : torch.Tensor
            Detector frame(s) of shape ``(Ndet, Ndet)`` or ``(B, Ndet, Ndet)``.
        probes : torch.Tensor
            Current probe vector(s) of shape ``(n_probes,)`` or ``(B, n_probes)``.
        """
        f = frames.detach().to(device=self.device, dtype=self.dtype)
        p = probes.detach().to(device=self.device, dtype=self.dtype)
        if f.ndim == 2:
            f = f.unsqueeze(0)
        if p.ndim == 1:
            p = p.unsqueeze(0)
        if f.ndim != 3 or f.shape[1:] != self.frame_shape:
            raise ValueError(
                f"frames must have shape (B, {self.frame_shape[0]}, {self.frame_shape[1]}), "
                f"got {tuple(f.shape)}"
            )
        if p.ndim != 2 or p.shape != (f.shape[0], self.n_probes):
            raise ValueError(
                f"probes must have shape ({f.shape[0]}, {self.n_probes}), got {tuple(p.shape)}"
            )

        B = f.shape[0]
        L_bins = self.L_max + 1
        if self._probe_fifo is None:
            self._probe_fifo = torch.zeros(
                (L_bins, B, self.n_probes), device=self.device, dtype=self.dtype
            )
        elif self._probe_fifo.shape[1] != B:
            raise ValueError(
                f"Batch size changed from {self._probe_fifo.shape[1]} to {B}; call reset() first."
            )

        # Shift FIFO: index 0 holds p_t, index ell holds p_{t - ell}
        if L_bins > 1:
            self._probe_fifo[1:] = self._probe_fifo[:-1].clone()
        self._probe_fifo[0] = p
        self._steps_seen += 1

        max_valid = min(self._steps_seen, L_bins)
        gamma = self.forgetting
        f_sum = f.sum(dim=0)  # (H, W)

        for ell in range(max_valid):
            p_lag = self._probe_fifo[ell]  # (B, n_probes)
            if gamma < 1.0:
                self.cross_sum[ell].mul_(gamma)
                self.frame_sum[ell].mul_(gamma)
                self.probe_sum[ell].mul_(gamma)
                self.lag_weight[ell].mul_(gamma)
            self.cross_sum[ell].add_(torch.einsum("bhw,bp->phw", f, p_lag))
            self.frame_sum[ell].add_(f_sum)
            self.probe_sum[ell].add_(p_lag.sum(dim=0))
            self.lag_weight[ell].add_(float(B))

    @torch.no_grad()
    def update_sequence(self, frames_seq, probes_seq):
        """Convenience wrapper streaming ``(T, H, W)`` / ``(B, T, H, W)`` sequences."""
        if frames_seq.ndim == 3:
            frames_seq = frames_seq.unsqueeze(0)
        if probes_seq.ndim == 2:
            probes_seq = probes_seq.unsqueeze(0)
        T = frames_seq.shape[1]
        for t in range(T):
            self.update(frames_seq[:, t], probes_seq[:, t])

    @torch.no_grad()
    def estimate(self):
        """Return empirical lagged response ``H`` of shape ``(L_max + 1, n_probes, Ndet, Ndet)``."""
        L_bins = self.L_max + 1
        H = torch.zeros_like(self.cross_sum)
        scale = self.command_sign * self.inv_var.view(self.n_probes, 1, 1)
        for ell in range(L_bins):
            w = self.lag_weight[ell]
            if w > 0:
                mean_f = self.frame_sum[ell] / w  # (H, W)
                mean_p = self.probe_sum[ell] / w  # (n_probes,)
                cov = self.cross_sum[ell] / w - mean_p.view(self.n_probes, 1, 1) * mean_f.unsqueeze(0)
                H[ell] = cov * scale
        return H


@dataclass
class VariationalFitResult:
    """Result returned by :meth:`DynamicTwinCalibrator.fit_stream_variational`."""

    losses: list
    schedule: DMEpochSchedule
    delay_model: MeanRevertingDelay
    settling: DMSettlingFilter
    m: torch.Tensor
    s: torch.Tensor
    tau_hat: torch.Tensor
    mu_tau: float
    alpha: float
    sigma_tau: float
    beta: torch.Tensor


@dataclass
class LagDemodFitResult:
    """Result returned by :meth:`DynamicTwinCalibrator.fit_lag_demodulated` and ``step_online``."""

    losses: list
    schedule: DMEpochSchedule
    mu_z: float
    sigma_z: float
    mu_tau: float
    sigma_tau: float
    beta: float
    optical_gains: torch.Tensor
    kernel: torch.Tensor
    reconstruction_matrix: object = None


class DynamicTwinCalibrator:
    """Dynamic twin calibrator for time-varying DM physics and stochastic delays.

    Wraps an existing ``(wfs, dm)`` optical digital twin (keeping ``wfs`` optics
    static in v1) and supports:

    - :meth:`fit_stream_variational` (Path A): chunked Gaussian variational ELBO
      smoothing on unsettled, turbulence-free streams ``(commands, frames)``.
    - :meth:`fit_lag_demodulated` & :meth:`step_online` (Path B): fast
      closed-loop calibration against lag-resolved probe cross-correlations
      ``H(ell)`` accumulated by :class:`ProbeLagAccumulator`, plus online
      reconstruction-matrix hot-swapping via
      :meth:`rebuild_reconstruction_matrix`.

    Parameters
    ----------
    wfs : WFS
        Wavefront sensor model (e.g. :class:`AI4AO.PyramidWFS`).
    dm : DeformableMirror
        Deformable mirror model.
    device : str or torch.device
        Compute device.
    ref_opd : float or torch.Tensor, optional
        Static reference OPD offset in meters added before propagation (default ``0``).
    ref_pupil : torch.Tensor, optional
        Optional static reference pupil amplitude mask ``(Nres, Nres)``.

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import PyramidWFS, DeformableMirror, DynamicTwinCalibrator
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> wfs_p = dict(p.WFSParams, Nres=12, sampling=3.0, useNoise=False, Modulation=2.0)
    >>> dm_p = dict(p.DMParams, Nactuator=5, Nmodes=4)
    >>> wfs = PyramidWFS(wfs_p, "cpu").eval()
    >>> dm = DeformableMirror(wfs_p, dm_p, "cpu").eval()
    Total number of actuators: 21
    Total number of actuators: 21
    >>> cal = DynamicTwinCalibrator(wfs, dm, "cpu")
    >>> R = cal.rebuild_reconstruction_matrix(dm.MakeZernikeM2C(4))
    >>> R.shape
    torch.Size([1296, 4])
    """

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
        p = self.ref_pupil.to(device=self.device, dtype=dtype if self.ref_pupil.is_floating_point() else None)
        if p.ndim == 2:
            return p.unsqueeze(0)
        return p

    def _ref_opd_tensor(self, dtype):
        if torch.is_tensor(self.ref_opd):
            return self.ref_opd.to(device=self.device, dtype=dtype)
        return self.ref_opd

    def fit_stream_variational(
        self,
        commands,
        frames,
        *,
        num_epochs: int = 1,
        active_params=None,
        epoch_times=None,
        D_max: int = 6,
        tau_max: float | None = None,
        init_mu_tau: float = 1.0,
        init_alpha: float = 0.75,
        init_sigma_z: float = 0.3,
        init_beta: float = 0.8,
        init_post_std: float = 0.25,
        fit_settling: bool = True,
        per_actuator_beta: bool = False,
        chunk_size: int = 32,
        n_iter: int = 150,
        lr_dm: float = 1e-2,
        lr_temporal: float = 5e-2,
        kl_weight: float = 1e-3,
        rw_weight: float = 1e-3,
        rw_weights=None,
        command_sign: float = 1.0,
        apply_last_epoch: bool = False,
        seed: int | None = None,
    ):
        """Fit epoch DM parameters, settling ``beta``, and stochastic AR(1) delay
        law on an unsettled, turbulence-free stream via chunked variational ELBO.

        Parameters
        ----------
        commands : torch.Tensor
            Zonal command stream of shape ``(T, totalAct)``.
        frames : torch.Tensor
            Observed noiseless/low-noise WFS frames of shape ``(T, Ndet, Ndet)``.
        num_epochs : int, optional
            Number of piecewise-constant DM epochs ``K >= 1`` (default ``1``).
        active_params : sequence of str, optional
            DM parameters to optimize per epoch (defaults to
            ``("rotationAngle", "shiftX", "shiftY", "radialScaling",
            "tangentialScaling", "anamorphosisAngle", "mechCoupling")``).
        epoch_times : sequence or torch.Tensor, optional
            Epoch center timestamps of length ``K``; defaults to frame-index
            centers of the ``K`` equal-length epochs.
        D_max : int, optional
            History buffer depth for :class:`DifferentiableDelayLine`
            (default ``6``).
        tau_max : float, optional
            Upper bound of :class:`MeanRevertingDelay` (defaults to
            ``float(D_max - 2)``).
        init_mu_tau : float, optional
            Initial nominal delay in frames (default ``1.0``).
        init_alpha : float, optional
            Initial AR(1) persistence in ``(0, 1)`` (default ``0.75``).
        init_sigma_z : float, optional
            Initial AR(1) innovation std in latent space (default ``0.3``).
        init_beta : float, optional
            Initial actuator settling rate in ``(0, 1)`` (default ``0.8``).
        init_post_std : float, optional
            Initial variational posterior std ``s_t`` in latent space (default ``0.25``).
        fit_settling : bool, optional
            Whether to optimize settling rate ``beta`` (default ``True``).
        per_actuator_beta : bool, optional
            Use per-actuator settling rates when ``fit_settling=True`` (default ``False``).
        chunk_size : int, optional
            Contiguous chunk length for state-carried forward unroll (default ``32``).
        n_iter : int, optional
            Number of Adam optimization iterations (default ``150``).
        lr_dm : float, optional
            Learning rate for DM epoch parameters (default ``1e-2``).
        lr_temporal : float, optional
            Learning rate for variational ``(m, raw_s)``, AR(1) prior parameters,
            and settling ``_logit_beta`` (default ``5e-2``).
        kl_weight : float, optional
            Weight on ``KL(q || p) / T`` relative to normalized frame MSE (default ``1e-3``).
        rw_weight : float, optional
            Weight on inter-epoch random-walk smoothness penalty (default ``1e-3``).
        rw_weights : dict, optional
            Optional per-parameter weights for :meth:`DMEpochSchedule.prior_loss`.
        command_sign : float, optional
            Sign applied to DM OPD before WFS propagation: ``+1.0`` for direct
            calibration pokes ``+dm(a_t)`` (default), ``-1.0`` for closed-loop
            residual convention ``-dm(a_t)``.
        apply_last_epoch : bool, optional
            If ``True``, copy the final epoch's fitted parameters onto ``self.dm``.
        seed : int, optional
            Optional seed for deterministic reparameterization draws ``xi``.

        Returns
        -------
        VariationalFitResult
        """
        dtype = self.dm._dtype
        device = self.device
        cmds = commands.to(device=device, dtype=dtype)
        obs = frames.to(device=device, dtype=dtype)
        if cmds.ndim != 2 or obs.ndim != 3 or cmds.shape[0] != obs.shape[0]:
            raise ValueError(
                f"Expected commands (T, totalAct) and frames (T, Ndet, Ndet), "
                f"got commands={tuple(cmds.shape)}, frames={tuple(obs.shape)}"
            )
        T, total_act = cmds.shape
        K = int(num_epochs)
        if K < 1:
            raise ValueError(f"num_epochs must be >= 1, got {K}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

        tau_max_val = float(D_max - 2) if tau_max is None else float(tau_max)
        if tau_max_val <= 0 or tau_max_val > D_max - 2:
            raise ValueError(f"tau_max must lie in (0, D_max - 2 = {D_max - 2}], got {tau_max_val}")

        if active_params is None:
            dm_active = (
                "rotationAngle",
                "shiftX",
                "shiftY",
                "radialScaling",
                "tangentialScaling",
                "anamorphosisAngle",
                "mechCoupling",
            )
        else:
            dm_active = tuple(p for p in active_params if p != "beta")

        # Assign contiguous equal-length epochs to frames 0..T-1
        epoch_ids = [min((t * K) // T, K - 1) for t in range(T)]
        if epoch_times is None:
            centers = []
            for k in range(K):
                idxs = [t for t, ek in enumerate(epoch_ids) if ek == k]
                centers.append(0.5 * (idxs[0] + idxs[-1]) if idxs else float(k))
            epoch_times = centers

        schedule = DMEpochSchedule(
            self.dm,
            num_epochs=K,
            active_params=dm_active,
            epoch_times=epoch_times,
        )

        # Initialize AR(1) delay model around init_mu_tau
        p_init = min(max(float(init_mu_tau) / tau_max_val, 1e-4), 1.0 - 1e-4)
        init_mu_z = math.log(p_init / (1.0 - p_init))
        delay_model = MeanRevertingDelay(
            tau_max=tau_max_val,
            mu_z=init_mu_z,
            alpha=init_alpha,
            sigma_z=init_sigma_z,
            device=device,
            dtype=dtype,
        )

        settling = DMSettlingFilter(
            total_act=total_act,
            beta=init_beta,
            per_actuator=per_actuator_beta,
            instantaneous=not fit_settling and init_beta == 1.0,
            device=device,
            dtype=dtype,
        )
        if not fit_settling:
            settling._logit_beta.requires_grad_(False)

        # Diagonal Gaussian variational posterior q(z_{1:T}) = prod_t N(m_t, s_t^2)
        m = nn.Parameter(torch.full((T,), init_mu_z, device=device, dtype=dtype))
        raw_s_init = _inv_softplus(max(float(init_post_std) - MeanRevertingDelay._SIGMA_EPS, 1e-6))
        raw_s = nn.Parameter(torch.full((T,), raw_s_init, device=device, dtype=dtype))

        # Dimensionless frame-energy normalization (detached, uses dynamic variance if non-zero)
        obs_centered = obs - obs.mean(dim=0, keepdim=True)
        ac_energy = obs_centered.pow(2).mean().detach()
        dc_energy = obs.pow(2).mean().detach()
        norm_energy = (ac_energy if ac_energy.item() > 1e-16 else dc_energy).clamp_min(1e-12)

        dm_params = list(schedule.parameters())
        temporal_params = [m, raw_s] + list(delay_model.parameters())
        if fit_settling:
            temporal_params.append(settling._logit_beta)

        param_groups = []
        if dm_params:
            param_groups.append({"params": dm_params, "lr": lr_dm})
        param_groups.append({"params": temporal_params, "lr": lr_temporal})
        optimizer = torch.optim.Adam(param_groups)

        # Static WFS in eval mode without detector noise
        wfs_was_training = self.wfs.training
        wfs_prev_noise = self.wfs.useNoise
        self.wfs.eval()
        self.wfs.useNoise = False

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        ref_pupil = self._ref_pupil_batched(chunk_size, dtype)
        ref_opd = self._ref_opd_tensor(dtype)

        losses = []
        try:
            for _ in range(int(n_iter)):
                optimizer.zero_grad(set_to_none=True)

                # Reparameterized draws for the full stream
                if gen is not None:
                    xi = torch.randn((T,), generator=gen, device=device, dtype=dtype)
                else:
                    xi = torch.randn((T,), device=device, dtype=dtype)

                delay_line = DifferentiableDelayLine(D_max=D_max)
                settling.reset()
                iter_data_loss = 0.0

                for start in range(0, T, chunk_size):
                    end = min(start + chunk_size, T)
                    L_c = end - start

                    delay_line.detach_state()
                    settling.detach_state()

                    s_c = F.softplus(raw_s[start:end]) + MeanRevertingDelay._SIGMA_EPS
                    z_c = m[start:end] + s_c * xi[start:end]
                    tau_c = delay_model.z_to_tau(z_c)

                    # Step delay line and settling filter across chunk
                    a_steps = []
                    for i in range(L_c):
                        c_t = cmds[start + i].unsqueeze(0)  # (1, totalAct)
                        u_t = delay_line.step(c_t, tau_c[i])
                        a_t = settling.step(u_t)
                        a_steps.append(a_t.squeeze(0))
                    a_chunk = torch.stack(a_steps, dim=0)  # (L_c, totalAct)

                    # Build IF_k ONCE per epoch overlapped by this chunk
                    chunk_epochs = epoch_ids[start:end]
                    opd_parts = []
                    i = 0
                    while i < L_c:
                        ek = chunk_epochs[i]
                        j = i + 1
                        while j < L_c and chunk_epochs[j] == ek:
                            j += 1
                        IF_k = schedule.build_epoch_if(ek)
                        opd_parts.append(schedule.forward_epoch(ek, a_chunk[i:j], IF_k=IF_k))
                        i = j
                    opd_chunk = torch.cat(opd_parts, dim=0)  # (L_c, Nres, Nres)

                    pred_chunk = self.wfs(command_sign * opd_chunk + ref_opd, pupil=ref_pupil)
                    chunk_mse = (pred_chunk - obs[start:end]).pow(2).mean() / norm_energy
                    weighted_mse = chunk_mse * (L_c / float(T))
                    weighted_mse.backward()
                    iter_data_loss += float(weighted_mse.detach().item())

                # Exact closed-form AR(1) KL + random-walk smoothness prior
                s_full = F.softplus(raw_s) + MeanRevertingDelay._SIGMA_EPS
                reg_loss = torch.zeros((), device=device, dtype=dtype)
                if kl_weight > 0.0:
                    reg_loss = reg_loss + float(kl_weight) * delay_model.kl_divergence(m, s_full) / float(T)
                if rw_weight > 0.0 and K > 1:
                    reg_loss = reg_loss + float(rw_weight) * schedule.prior_loss(weights=rw_weights)
                if reg_loss.requires_grad:
                    reg_loss.backward()

                optimizer.step()
                losses.append(iter_data_loss + float(reg_loss.detach().item()))
        finally:
            self.wfs.useNoise = wfs_prev_noise
            if wfs_was_training:
                self.wfs.train()

        if apply_last_epoch:
            schedule.apply_to_dm(K - 1)

        with torch.no_grad():
            s_final = F.softplus(raw_s) + MeanRevertingDelay._SIGMA_EPS
            nodes, weights = _gh9_nodes_weights(device, dtype)
            z_q = m.unsqueeze(-1) + math.sqrt(2.0) * s_final.unsqueeze(-1) * nodes
            tau_hat = (weights * delay_model.z_to_tau(z_q)).sum(dim=-1)
            mu_tau_t, sigma_tau_t = delay_moments_from_latent(
                delay_model.mu_z, delay_model.stationary_std, tau_max_val
            )

        return VariationalFitResult(
            losses=losses,
            schedule=schedule,
            delay_model=delay_model,
            settling=settling,
            m=m.detach().clone(),
            s=s_final.detach().clone(),
            tau_hat=tau_hat.detach().clone(),
            mu_tau=float(mu_tau_t.item()),
            alpha=float(delay_model.alpha.item()),
            sigma_tau=float(sigma_tau_t.item()),
            beta=settling.beta.detach().clone(),
        )

    def fit_lag_demodulated(
        self,
        H_obs,
        probe_modes,
        *,
        active_params=None,
        tau_max: float | None = None,
        loop_step_offset: int = 1,
        init_mu_tau: float | None = None,
        init_sigma_z: float = 0.2,
        init_beta: float = 0.9,
        fit_settling: bool = False,
        fit_optical_gain: bool = True,
        n_iter: int = 120,
        lr_dm: float = 1e-2,
        lr_temporal: float = 5e-2,
        lr_gain: float = 5e-2,
        rw_weight: float = 0.0,
        anchor_raw=None,
        batch_size: int = 30,
        apply_to_dm: bool = True,
    ):
        """Fit DM epoch parameters, ``(mu_tau, sigma_tau)``, ``beta``, and
        per-probe optical gains against empirical lagged probe responses ``H_obs``.

        Parameters
        ----------
        H_obs : torch.Tensor
            Empirical lagged response of shape ``(L_max + 1, nProbes, Ndet, Ndet)``
            from :class:`ProbeLagAccumulator`.
        probe_modes : torch.Tensor
            Probe-to-actuator matrix ``P`` of shape ``(totalAct, nProbes)``.
        active_params : sequence of str, optional
            DM parameters to optimize. Defaults to relay geometry +
            ``mechCoupling`` (freezing global ``sign`` when
            ``fit_optical_gain=True`` to avoid stroke/gain degeneracy).
        tau_max : float, optional
            Upper delay bound in frames (defaults to ``max(L_max - loop_step_offset, 1.0)``).
        loop_step_offset : int, optional
            Frame offset between command issuance and first sensed detector
            frame (default ``1`` for standard AO closed-loop timing).
        init_mu_tau : float, optional
            Initial delay mean in frames. Estimated automatically from the
            lag-energy centroid of ``H_obs`` when ``None``.
        init_sigma_z : float, optional
            Initial marginal latent delay std (default ``0.2``).
        init_beta : float, optional
            Initial DM settling rate (default ``0.9``; fixed at ``1.0`` when
            ``fit_settling=False``).
        fit_settling : bool, optional
            Whether to jointly fit DM settling ``beta`` (default ``False``).
        fit_optical_gain : bool, optional
            Whether to fit positive per-probe optical-gain scalars ``g_j``
            (default ``True``).
        n_iter : int, optional
            Number of Adam iterations (default ``120``).
        lr_dm, lr_temporal, lr_gain : float, optional
            Per-group Adam learning rates.
        rw_weight : float, optional
            Anchor smoothness penalty ``rw_weight * sum ||theta - anchor||^2``
            toward ``anchor_raw`` (previous epoch's raw DM parameters).
        anchor_raw : dict[str, torch.Tensor], optional
            Previous epoch's raw DM parameters in native scaled space.
        batch_size : int, optional
            Batch size passed to ``wfs.BuildInteractionMatrix`` (default ``30``).
        apply_to_dm : bool, optional
            If ``True`` (default), copy fitted parameters onto ``self.dm``.

        Returns
        -------
        LagDemodFitResult
        """
        dtype = self.dm._dtype
        device = self.device
        H_target = H_obs.to(device=device, dtype=dtype)
        P = probe_modes.to(device=device, dtype=dtype)
        if H_target.ndim != 4:
            raise ValueError(
                f"H_obs must have shape (L_max + 1, nProbes, Ndet, Ndet), got {tuple(H_target.shape)}"
            )
        L_bins, n_probes, H_det, W_det = H_target.shape
        L_max = L_bins - 1
        if P.ndim != 2 or P.shape[1] != n_probes:
            raise ValueError(
                f"probe_modes must have shape (totalAct, {n_probes}), got {tuple(P.shape)}"
            )

        if active_params is None:
            dm_active = (
                "rotationAngle",
                "shiftX",
                "shiftY",
                "radialScaling",
                "tangentialScaling",
                "anamorphosisAngle",
                "mechCoupling",
            )
        else:
            dm_active = tuple(p for p in active_params if p != "beta")

        schedule = DMEpochSchedule(self.dm, num_epochs=1, active_params=dm_active)

        tau_max_val = (
            float(max(L_max - loop_step_offset, 1.0)) if tau_max is None else float(tau_max)
        )
        if init_mu_tau is None:
            # Estimate initial lag centroid from H_obs energy for lags >= loop_step_offset
            valid_H = H_target[loop_step_offset:]
            energies = valid_H.pow(2).sum(dim=(1, 2, 3))
            if energies.sum().item() > 0:
                lags = torch.arange(energies.shape[0], device=device, dtype=dtype)
                centroid = float(((lags * energies).sum() / energies.sum()).item())
            else:
                centroid = 0.5 * tau_max_val
            init_mu_tau_val = min(max(centroid, 0.1 * tau_max_val), 0.9 * tau_max_val)
        else:
            init_mu_tau_val = float(init_mu_tau)

        p_init = min(max(init_mu_tau_val / tau_max_val, 1e-4), 1.0 - 1e-4)
        mu_z = nn.Parameter(torch.tensor(math.log(p_init / (1.0 - p_init)), device=device, dtype=dtype))
        raw_sigma_z = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(init_sigma_z) - 1e-6, 1e-6)), device=device, dtype=dtype)
        )

        if fit_settling:
            b_clamped = min(max(float(init_beta), 1e-4), 1.0 - 1e-4)
            logit_beta = nn.Parameter(
                torch.tensor(math.log(b_clamped / (1.0 - b_clamped)), device=device, dtype=dtype)
            )
        else:
            logit_beta = None

        if fit_optical_gain:
            raw_gains = nn.Parameter(
                torch.full((n_probes,), _inv_softplus(1.0 - 1e-6), device=device, dtype=dtype)
            )
        else:
            raw_gains = None

        target_norm2 = H_target.pow(2).sum().detach().clamp_min(1e-12)
        ref_pupil = self._ref_pupil_batched(n_probes, dtype)
        ref_opd = self._ref_opd_tensor(dtype)

        param_groups = []
        dm_params = list(schedule.parameters())
        if dm_params:
            param_groups.append({"params": dm_params, "lr": lr_dm})
        temp_params = [mu_z, raw_sigma_z]
        if logit_beta is not None:
            temp_params.append(logit_beta)
        param_groups.append({"params": temp_params, "lr": lr_temporal})
        if raw_gains is not None:
            param_groups.append({"params": [raw_gains], "lr": lr_gain})
        optimizer = torch.optim.Adam(param_groups)

        wfs_was_training = self.wfs.training
        wfs_prev_noise = self.wfs.useNoise
        self.wfs.eval()
        self.wfs.useNoise = False

        losses = []
        try:
            for _ in range(int(n_iter)):
                optimizer.zero_grad(set_to_none=True)

                IF_0 = schedule.build_epoch_if(0)
                modes = torch.einsum("mc,cwh->mwh", P.T, IF_0)
                self.wfs.BuildInteractionMatrix(
                    modes,
                    pupil=ref_pupil,
                    batch_size=batch_size,
                    opdOffset=ref_opd,
                )
                D_probe = self.wfs.iMat.reshape(n_probes, H_det, W_det)

                if raw_gains is not None:
                    gains = F.softplus(raw_gains) + 1e-6
                    scaled_D = gains.view(n_probes, 1, 1) * D_probe
                else:
                    scaled_D = D_probe

                sig_z = F.softplus(raw_sigma_z) + 1e-6
                beta_val = torch.sigmoid(logit_beta) if logit_beta is not None else None
                h_bar = expected_lag_kernel(
                    mu_z,
                    sig_z,
                    beta_val,
                    tau_max=tau_max_val,
                    L_max=L_max,
                    loop_step_offset=loop_step_offset,
                )  # (L_max + 1,)

                H_pred = h_bar.view(L_bins, 1, 1, 1) * scaled_D.unsqueeze(0)
                loss = (H_pred - H_target).pow(2).sum() / target_norm2

                if rw_weight > 0.0 and anchor_raw is not None:
                    anchor_pen = torch.zeros((), device=device, dtype=dtype)
                    for name, param in schedule.epoch_params.items():
                        if name in anchor_raw:
                            anc = anchor_raw[name].to(device=device, dtype=dtype)
                            anchor_pen = anchor_pen + (param[0] - anc).pow(2).sum()
                    loss = loss + float(rw_weight) * anchor_pen

                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().item()))
        finally:
            self.wfs.useNoise = wfs_prev_noise
            if wfs_was_training:
                self.wfs.train()

        if apply_to_dm:
            schedule.apply_to_dm(0)

        with torch.no_grad():
            sig_z_final = F.softplus(raw_sigma_z) + 1e-6
            beta_final = torch.sigmoid(logit_beta) if logit_beta is not None else None
            kernel_final = expected_lag_kernel(
                mu_z,
                sig_z_final,
                beta_final,
                tau_max=tau_max_val,
                L_max=L_max,
                loop_step_offset=loop_step_offset,
            )
            mu_tau_t, sigma_tau_t = delay_moments_from_latent(mu_z, sig_z_final, tau_max_val)
            gains_final = (
                F.softplus(raw_gains) + 1e-6
                if raw_gains is not None
                else torch.ones(n_probes, device=device, dtype=dtype)
            )

        return LagDemodFitResult(
            losses=losses,
            schedule=schedule,
            mu_z=float(mu_z.item()),
            sigma_z=float(sig_z_final.item()),
            mu_tau=float(mu_tau_t.item()),
            sigma_tau=float(sigma_tau_t.item()),
            beta=float(beta_final.item()) if beta_final is not None else 1.0,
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
        reset_accumulator: bool = False,
        batch_size: int = 30,
        **fit_kwargs,
    ):
        """Run one online closed-loop calibration epoch and hot-swap ``R_k``.

        Reads ``H_obs`` from a :class:`ProbeLagAccumulator` (or accepts a tensor
        directly), runs :meth:`fit_lag_demodulated` anchored to the previous
        epoch's fitted DM state, syncs the updated DM parameters onto
        ``self.dm``, and rebuilds ``self.wfs.reconstructionMatrix`` online.
        """
        if isinstance(H_or_accumulator, ProbeLagAccumulator):
            H_obs = H_or_accumulator.estimate()
            acc = H_or_accumulator
        else:
            H_obs = H_or_accumulator
            acc = None

        fit_kwargs.setdefault("anchor_raw", self._last_anchor_raw)
        fit_kwargs["apply_to_dm"] = True
        fit_kwargs.setdefault("batch_size", batch_size)

        result = self.fit_lag_demodulated(H_obs, probe_modes, **fit_kwargs)
        self._last_anchor_raw = {
            name: param[0].detach().clone()
            for name, param in result.schedule.epoch_params.items()
        }
        result.reconstruction_matrix = self.rebuild_reconstruction_matrix(
            M2C, batch_size=batch_size, enable_grad=False
        )

        if reset_accumulator and acc is not None:
            acc.reset()
        return result


__all__ = [
    "delay_moments_from_latent",
    "expected_lag_kernel",
    "ProbeLagAccumulator",
    "VariationalFitResult",
    "LagDemodFitResult",
    "DynamicTwinCalibrator",
]
