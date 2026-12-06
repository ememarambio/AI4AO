"""Differentiable temporal primitives for adaptive optics digital twins.

Provides :math:`C^1`-smooth fractional subsystem delay lines
(:func:`catmull_rom_weights`, :func:`catmull_rom_interp`,
:class:`DifferentiableDelayLine`), reparameterized mean-reverting stochastic
latency processes (:class:`MeanRevertingDelay`), 1st-order deformable mirror
actuator settling dynamics (:class:`DMSettlingFilter`), and epoch-scheduled
time-varying DM physics (:class:`DMEpochSchedule`). All operations are
out-of-place and preserve ``float64`` precision for ``torch.autograd.gradcheck``.
"""

import math

import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]


def _inv_softplus(y: float) -> float:
    """Stable inverse of ``softplus(x) = log(1 + exp(x))`` for ``y > 0``."""
    if y <= 0.0:
        raise ValueError(f"inv_softplus requires y > 0, got {y}")
    if y > 20.0:
        return y + math.log(-math.expm1(-y))
    return math.log(math.expm1(y))


def catmull_rom_weights(u):
    """Evaluate the 4-tap Keys (:math:`a = -0.5`) Catmull-Rom cubic weights.

    For fractional offset :math:`u \\in [0, 1]` between knots :math:`k` and
    :math:`k + 1`, returns ``[w_{-1}(u), w_0(u), w_1(u), w_2(u)]`` along a new
    trailing dimension:

    .. math::

        w_{-1}(u) &= -\\tfrac{1}{2}u + u^2 - \\tfrac{1}{2}u^3, \\\\
        w_0(u)    &= 1 - \\tfrac{5}{2}u^2 + \\tfrac{3}{2}u^3, \\\\
        w_1(u)    &= \\tfrac{1}{2}u + 2u^2 - \\tfrac{3}{2}u^3, \\\\
        w_2(u)    &= -\\tfrac{1}{2}u^2 + \\tfrac{1}{2}u^3.

    Parameters
    ----------
    u : float or torch.Tensor
        Fractional offset(s) of arbitrary shape ``(*S,)``.

    Returns
    -------
    torch.Tensor
        Weight tensor of shape ``(*S, 4)`` summing identically to ``1``.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Temporal import catmull_rom_weights
    >>> catmull_rom_weights(torch.tensor(0.0)).tolist()
    [0.0, 1.0, 0.0, 0.0]
    >>> round(catmull_rom_weights(torch.tensor(0.35)).sum().item(), 6)
    1.0
    """
    if not torch.is_tensor(u):
        u = torch.as_tensor(u, dtype=torch.get_default_dtype())
    elif not u.is_floating_point():
        u = u.to(dtype=torch.get_default_dtype())
    u2 = u * u
    u3 = u2 * u
    w_m1 = -0.5 * u + u2 - 0.5 * u3
    w_0 = 1.0 - 2.5 * u2 + 1.5 * u3
    w_1 = 0.5 * u + 2.0 * u2 - 1.5 * u3
    w_2 = -0.5 * u2 + 0.5 * u3
    return torch.stack((w_m1, w_0, w_1, w_2), dim=-1)


def catmull_rom_interp(values, positions, dim=1):
    """Interpolate ``values`` along axis ``dim`` with the 4-tap Catmull-Rom kernel.

    Uses clamped boundary tap indices
    ``(max(k - 1, 0), k, min(k + 1, L - 1), min(k + 2, L - 1))`` where
    ``k = clamp(floor(positions), 0, L - 2)`` and ``u = positions - k``.
    Reproduces exact discrete lookup at integer knots and is :math:`C^1`-smooth
    across interior integer boundaries.

    Parameters
    ----------
    values : torch.Tensor
        Source tensor of shape ``(*lead, L, *trail)`` with ``L = values.shape[dim]``.
    positions : float or torch.Tensor
        Continuous index coordinate(s) in ``[0, L - 1]``. Supports:

        - a scalar (``float`` or 0-D tensor) applied to all slices along ``dim``;
        - when ``dim > 0``: a ``(*lead,)`` tensor (one coordinate per batch
          element, e.g. ``(B,)`` for ``values`` of shape ``(B, D_max, *S)``) or
          a length-1 1-D tensor broadcast across the batch;
        - when ``dim == 0``: any ``(*Q,)`` tensor of query coordinates evaluated
          against the shared knots ``(L, *trail)``, returning ``(*Q, *trail)``.
    dim : int, optional
        Axis of ``values`` to interpolate along (default ``1``).

    Returns
    -------
    torch.Tensor
        Interpolated tensor with ``dim`` contracted out (or replaced by ``*Q``
        when ``dim == 0`` and ``positions`` is non-scalar).

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Temporal import catmull_rom_interp
    >>> knots = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    >>> round(catmull_rom_interp(knots, 1.5, dim=0).item(), 6)
    1.5
    """
    if not torch.is_tensor(values):
        raise TypeError(f"values must be a torch.Tensor, got {type(values).__name__}")
    if values.ndim == 0:
        raise ValueError("values must have at least 1 dimension.")

    d = dim % values.ndim
    L = values.shape[d]
    if L < 1:
        raise ValueError(f"values.shape[{d}] must be >= 1, got {L}")

    if torch.is_tensor(positions):
        pos = positions.to(device=values.device, dtype=values.dtype)
    else:
        pos = torch.as_tensor(positions, device=values.device, dtype=values.dtype)

    lead_shape = values.shape[:d]
    trail_shape = values.shape[d + 1 :]

    if d > 0 and pos.ndim == 1 and pos.shape[0] == 1 and lead_shape != (1,):
        pos = pos.squeeze(0)

    # Degenerate single-knot tensor
    if L == 1:
        base = values.select(d, 0)
        if pos.ndim == 0 or (d > 0 and pos.shape == lead_shape):
            return base
        if d == 0:
            return base.expand(*pos.shape, *trail_shape)
        raise ValueError(
            f"Incompatible positions shape {tuple(pos.shape)} for values shape {tuple(values.shape)} at dim={d}."
        )

    k = torch.floor(pos.detach()).long().clamp(0, L - 2)
    u = pos - k.to(pos.dtype)
    w = catmull_rom_weights(u)  # (*pos_shape, 4)

    i_m1 = (k - 1).clamp(min=0)
    i_0 = k
    i_1 = (k + 1).clamp(max=L - 1)
    i_2 = (k + 2).clamp(max=L - 1)

    if pos.ndim == 0:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=0)  # (4,)
        taps = torch.index_select(values, d, idx)  # (*lead, 4, *trail)
        w_view = w.view(*([1] * d), 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=d)

    if d == 0:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=-1)  # (*Q, 4)
        taps = values[idx]  # (*Q, 4, *trail)
        w_view = w.view(*pos.shape, 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=pos.ndim)

    if pos.shape == lead_shape:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=-1)  # (*lead, 4)
        idx_exp = idx.view(*lead_shape, 4, *([1] * len(trail_shape))).expand(
            *lead_shape, 4, *trail_shape
        )
        taps = torch.gather(values, d, idx_exp)  # (*lead, 4, *trail)
        w_view = w.view(*lead_shape, 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=d)

    raise ValueError(
        f"Incompatible positions shape {tuple(pos.shape)} for values shape {tuple(values.shape)} at dim={d}."
    )


class DifferentiableDelayLine(nn.Module):
    """Differentiable FIFO buffer with :math:`C^1` fractional lag readout.

    Maintains an out-of-place tensor history buffer ``history`` of shape
    ``(B, D_max, *S)`` with the newest sample at index ``0`` and unread slots
    zero-initialized. Continuous fractional lags ``tau`` in frames
    (``0 <= tau <= D_max - 2``) are evaluated with the 4-tap Keys Catmull-Rom
    cubic kernel, reproducing :class:`AI4AO.Utils.DelayLine` exactly at integer
    lags while providing continuous gradients with respect to both buffered
    signals and ``tau``.

    Parameters
    ----------
    D_max : int
        Total number of stored history slots (must be ``>= 2``). Supports
        continuous lags ``tau`` in ``[0, D_max - 2]`` frames.
    tau : float or torch.Tensor, optional
        Default lag in frames used when :meth:`read` / :meth:`step` /
        :meth:`forward` is called without an explicit ``tau``.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Temporal import DifferentiableDelayLine
    >>> dl = DifferentiableDelayLine(D_max=6)
    >>> for k in range(4):
    ...     _ = dl.push(torch.full((1, 2), float(k)))
    >>> dl.read(0.0).tolist()
    [[3.0, 3.0]]
    >>> dl.read(2.0).tolist()
    [[1.0, 1.0]]
    """

    def __init__(self, D_max: int, tau=None):
        super().__init__()
        if isinstance(D_max, bool) or int(D_max) != D_max or D_max < 2:
            raise ValueError(f"D_max must be an integer >= 2, got {D_max!r}")
        self.D_max = int(D_max)
        self.max_delay = self.D_max - 2
        self.tau = tau
        self.history = None

    def _apply(self, fn):
        super()._apply(fn)
        if self.history is not None and torch.is_tensor(self.history):
            self.history = fn(self.history)
        if (
            self.tau is not None
            and torch.is_tensor(self.tau)
            and not isinstance(self.tau, nn.Parameter)
        ):
            self.tau = fn(self.tau)
        return self

    def reset(self, batch_size=None, sample_shape=None, *, device=None, dtype=None, history=None):
        """Reset or initialize the delay history buffer.

        Parameters
        ----------
        batch_size : int, optional
            If provided together with ``sample_shape``, pre-allocates an
            all-zero buffer of shape ``(batch_size, D_max, *sample_shape)``.
        sample_shape : tuple of int, optional
            Trailing per-sample shape ``*S``.
        device : str or torch.device, optional
            Device for pre-allocated zero buffer.
        dtype : torch.dtype, optional
            Dtype for pre-allocated zero buffer.
        history : torch.Tensor, optional
            Explicit initial buffer of shape ``(B, D_max, *S)``.
        """
        if history is not None:
            if history.ndim < 2 or history.shape[1] != self.D_max:
                raise ValueError(
                    f"history must have shape (B, {self.D_max}, *S), got {tuple(history.shape)}"
                )
            self.history = history
        elif batch_size is not None and sample_shape is not None:
            self.history = torch.zeros(
                (int(batch_size), self.D_max, *tuple(sample_shape)),
                device=device,
                dtype=dtype,
            )
        else:
            self.history = None
        return self

    def detach_state(self):
        """Detach the stored history buffer from the current autograd graph."""
        if self.history is not None:
            self.history = self.history.detach()
        return self

    def push(self, x):
        """Insert a new sample ``x`` of shape ``(B, *S)`` at slot ``0`` out-of-place.

        Parameters
        ----------
        x : torch.Tensor
            Newest tensor sample of shape ``(B, *S)``.

        Returns
        -------
        torch.Tensor
            Updated history buffer of shape ``(B, D_max, *S)``.
        """
        if not torch.is_tensor(x) or x.ndim < 1:
            raise ValueError(f"push() expects a tensor with shape (B, *S), got {type(x).__name__}")
        if self.history is None:
            zeros = torch.zeros(
                (x.shape[0], self.D_max - 1, *x.shape[1:]),
                device=x.device,
                dtype=x.dtype,
            )
            self.history = torch.cat([x.unsqueeze(1), zeros], dim=1)
        else:
            if x.shape[0] != self.history.shape[0] or x.shape[1:] != self.history.shape[2:]:
                raise ValueError(
                    f"Sample shape {tuple(x.shape)} does not match buffer "
                    f"(B={self.history.shape[0]}, *S={tuple(self.history.shape[2:])})."
                )
            self.history = torch.cat([x.unsqueeze(1), self.history[:, :-1]], dim=1)
        return self.history

    def read(self, tau=None, *, history=None):
        """Read delayed values at fractional lag ``tau`` in frames.

        Parameters
        ----------
        tau : float or torch.Tensor, optional
            Fractional lag in ``[0, D_max - 2]`` frames: Python float/int,
            0-D tensor, ``(1,)``, ``(B,)``, or ``(B, 1)`` tensor. Defaults to
            ``self.tau``.
        history : torch.Tensor, optional
            Explicit history tensor ``(B, D_max, *S)`` to read from instead of
            ``self.history`` (useful for pure functional ``gradcheck``).

        Returns
        -------
        torch.Tensor
            Delayed tensor of shape ``(B, *S)``.
        """
        H = self.history if history is None else history
        if H is None:
            raise RuntimeError("DifferentiableDelayLine.read() before any push()")
        if H.ndim < 2 or H.shape[1] != self.D_max:
            raise ValueError(
                f"history must have shape (B, {self.D_max}, *S), got {tuple(H.shape)}"
            )

        lag = self.tau if tau is None else tau
        if lag is None:
            raise ValueError("tau must be provided to read(tau) or at construction.")

        if torch.is_tensor(lag):
            lag_t = lag.to(device=H.device, dtype=H.dtype)
        else:
            lag_t = torch.as_tensor(lag, device=H.device, dtype=H.dtype)

        if lag_t.ndim == 2 and lag_t.shape == (H.shape[0], 1):
            lag_t = lag_t.squeeze(-1)

        if torch.any(lag_t < 0) or torch.any(lag_t > self.max_delay):
            raise ValueError(
                f"tau must lie in [0, {self.max_delay}] frames (D_max={self.D_max}), "
                f"got min={lag_t.detach().min().item():.6g}, max={lag_t.detach().max().item():.6g}."
            )

        return catmull_rom_interp(H, lag_t, dim=1)

    def step(self, x, tau=None):
        """Push ``x`` and immediately read out the delayed tensor at ``tau``."""
        self.push(x)
        return self.read(tau)

    def forward(self, x, tau=None):
        """Alias for :meth:`step` so the delay line can be invoked as an ``nn.Module``."""
        return self.step(x, tau)

    def unroll(self, seq, tau=None):
        """Push and read a sequence ``seq`` of shape ``(B, T, *S)`` over ``T`` frames.

        Parameters
        ----------
        seq : torch.Tensor
            Input sequence of shape ``(B, T, *S)``.
        tau : float or torch.Tensor, optional
            Lag(s) in frames: scalar, ``(T,)`` per-step lag, ``(B, T)``
            per-batch per-step lag, ``(B, 1)`` per-batch constant lag, or
            ``(B,)`` when ``B != T``. Defaults to ``self.tau``.

        Returns
        -------
        torch.Tensor
            Delayed sequence of shape ``(B, T, *S)``.
        """
        if seq.ndim < 2:
            raise ValueError(f"seq must have shape (B, T, *S), got {tuple(seq.shape)}")
        B, T = seq.shape[0], seq.shape[1]
        lag = self.tau if tau is None else tau
        if lag is None:
            raise ValueError("tau must be provided to unroll(seq, tau) or at construction.")

        lag_t = (
            lag.to(device=seq.device, dtype=seq.dtype)
            if torch.is_tensor(lag)
            else torch.as_tensor(lag, device=seq.device, dtype=seq.dtype)
        )

        if lag_t.ndim == 0 or (lag_t.ndim == 1 and lag_t.shape[0] == 1):
            step_lags = [lag_t] * T
        elif lag_t.ndim == 1:
            if lag_t.shape[0] == T:
                step_lags = [lag_t[t] for t in range(T)]
            elif lag_t.shape[0] == B:
                step_lags = [lag_t] * T
            else:
                raise ValueError(
                    f"1-D tau of length {lag_t.shape[0]} matches neither T={T} nor B={B}."
                )
        elif lag_t.ndim == 2:
            if lag_t.shape == (B, T):
                step_lags = [lag_t[:, t] for t in range(T)]
            elif lag_t.shape == (1, T):
                step_lags = [lag_t[0, t] for t in range(T)]
            elif lag_t.shape == (B, 1):
                step_lags = [lag_t[:, 0]] * T
            else:
                raise ValueError(
                    f"2-D tau must have shape ({B}, {T}), (1, {T}), or ({B}, 1), got {tuple(lag_t.shape)}."
                )
        else:
            raise ValueError(f"tau must be 0-D, 1-D, or 2-D, got {lag_t.ndim}-D.")

        outputs = [self.step(seq[:, t], step_lags[t]) for t in range(T)]
        return torch.stack(outputs, dim=1)


class MeanRevertingDelay(nn.Module):
    """Reparameterized stationary AR(1) / discrete Ornstein-Uhlenbeck delay model.

    Models stochastic subsystem latency in unconstrained latent space ``z_t``:

    .. math::

        z_0 &= \\mu_z + \\frac{\\sigma_z}{\\sqrt{1 - \\alpha^2}}\\,\\epsilon_0, \\\\
        z_t &= (1 - \\alpha)\\mu_z + \\alpha z_{t-1} + \\sigma_z \\epsilon_t \\quad (t \\ge 1),

    with :math:`\\epsilon_t \\sim \\mathcal{N}(0, 1)`,
    :math:`\\alpha = \\operatorname{sigmoid}(\\text{raw\\_alpha}) \\in (0, 1)`,
    and :math:`\\sigma_z = \\operatorname{softplus}(\\text{raw\\_sigma}) + 10^{-6}`,
    mapped smoothly into valid delay-line bounds via
    :math:`\\tau_t = \\tau_{\\max}\\,\\operatorname{sigmoid}(z_t) \\in (0, \\tau_{\\max})`.

    Parameters
    ----------
    tau_max : float
        Upper delay bound in frames (must be ``> 0`` and ``<= D_max - 2`` when
        paired with :class:`DifferentiableDelayLine`).
    mu_z : float, optional
        Initial latent stationary mean (default ``0.0``).
    alpha : float, optional
        Initial AR(1) lag-1 autocorrelation in ``(0, 1)`` (default ``0.8``).
    sigma_z : float, optional
        Initial innovation standard deviation ``> 1e-6`` (default ``0.3``).
    device : str or torch.device, optional
        Device for parameters.
    dtype : torch.dtype, optional
        Floating-point dtype for parameters.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Temporal import MeanRevertingDelay
    >>> mrd = MeanRevertingDelay(tau_max=4.0, mu_z=0.0, alpha=0.5, sigma_z=0.4)
    >>> eps = torch.zeros(2, 5)
    >>> tau = mrd.sample_trajectory(5, eps=eps)
    >>> tau.shape
    torch.Size([2, 5])
    >>> round(tau[0, 0].item(), 6)
    2.0
    """

    _SIGMA_EPS = 1e-6

    def __init__(
        self,
        tau_max: float,
        mu_z: float = 0.0,
        alpha: float = 0.8,
        sigma_z: float = 0.3,
        *,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if tau_max <= 0:
            raise ValueError(f"tau_max must be > 0, got {tau_max}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
        if sigma_z <= self._SIGMA_EPS:
            raise ValueError(f"sigma_z must be > {self._SIGMA_EPS}, got {sigma_z}")

        self.tau_max = float(tau_max)
        raw_alpha_val = math.log(alpha / (1.0 - alpha))
        raw_sigma_val = _inv_softplus(sigma_z - self._SIGMA_EPS)

        self.mu_z = nn.Parameter(torch.tensor(float(mu_z), device=device, dtype=dtype))
        self.raw_alpha = nn.Parameter(torch.tensor(raw_alpha_val, device=device, dtype=dtype))
        self.raw_sigma = nn.Parameter(torch.tensor(raw_sigma_val, device=device, dtype=dtype))
        self.z = None

    def _apply(self, fn):
        super()._apply(fn)
        if self.z is not None and torch.is_tensor(self.z):
            self.z = fn(self.z)
        return self

    @property
    def alpha(self):
        """AR(1) persistence parameter in ``(0, 1)``."""
        return torch.sigmoid(self.raw_alpha)

    @property
    def sigma_z(self):
        """Innovation standard deviation ``softplus(raw_sigma) + 1e-6``."""
        return F.softplus(self.raw_sigma) + self._SIGMA_EPS

    @property
    def stationary_var(self):
        """Stationary latent variance :math:`v_0 = \\sigma_z^2 / (1 - \\alpha^2)`."""
        a = self.alpha
        return self.sigma_z.pow(2) / (1.0 - a.pow(2))

    @property
    def stationary_std(self):
        """Stationary latent standard deviation :math:`\\sqrt{v_0}`."""
        a = self.alpha
        return self.sigma_z / torch.sqrt(1.0 - a.pow(2))

    @property
    def mu_tau(self):
        """Nominal delay :math:`\\tau_{\\max}\\,\\operatorname{sigmoid}(\\mu_z)` in frames."""
        return self.z_to_tau(self.mu_z)

    def z_to_tau(self, z):
        """Map unconstrained latent delay ``z`` smoothly into ``(0, tau_max)`` frames."""
        return self.tau_max * torch.sigmoid(z)

    def tau_to_z(self, tau):
        """Inverse map from ``tau`` in ``(0, tau_max)`` frames to latent ``z``."""
        p = torch.as_tensor(tau, device=self.mu_z.device, dtype=self.mu_z.dtype) / self.tau_max
        return torch.logit(p.clamp(1e-6, 1.0 - 1e-6))

    def reset(self, z0=None):
        """Reset stateful latent variable ``z`` (``None`` starts from stationary draw)."""
        self.z = z0
        return self

    def detach_state(self):
        """Detach stateful latent variable ``z`` from the autograd graph."""
        if self.z is not None:
            self.z = self.z.detach()
        return self

    def step(self, batch_size=1, eps=None, *, return_z=False):
        """Advance the stateful AR(1) latent delay by one frame.

        Parameters
        ----------
        batch_size : int, optional
            Number of parallel delay trajectories when ``eps`` is ``None``
            (default ``1``).
        eps : torch.Tensor, optional
            Standard normal innovation tensor of shape ``(batch_size,)`` (or
            matching ``self.z``). Drawn from :math:`\\mathcal{N}(0, 1)` when
            ``None``.
        return_z : bool, optional
            If ``True``, return ``(tau, z)``; otherwise return ``tau`` only.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Bounded delay ``tau`` in frames (and latent ``z`` if ``return_z``).
        """
        if eps is None:
            shape = self.z.shape if self.z is not None else (int(batch_size),)
            eps_t = torch.randn(shape, device=self.mu_z.device, dtype=self.mu_z.dtype)
        else:
            eps_t = (
                eps.to(device=self.mu_z.device, dtype=self.mu_z.dtype)
                if torch.is_tensor(eps)
                else torch.as_tensor(eps, device=self.mu_z.device, dtype=self.mu_z.dtype)
            )

        if self.z is None:
            z_next = self.mu_z + self.stationary_std * eps_t
        else:
            a = self.alpha
            z_next = (1.0 - a) * self.mu_z + a * self.z + self.sigma_z * eps_t

        self.z = z_next
        tau = self.z_to_tau(z_next)
        return (tau, z_next) if return_z else tau

    def sample_trajectory(self, T: int, batch_size: int = 1, eps=None, *, return_z: bool = False):
        """Sample a length-``T`` stationary AR(1) delay trajectory (stateless).

        Does not mutate ``self.z``. Preserves full pathwise reparameterization
        gradients with respect to ``(mu_z, raw_alpha, raw_sigma)`` and ``eps``.

        Parameters
        ----------
        T : int
            Trajectory length in frames (must be ``>= 1``).
        batch_size : int, optional
            Number of trajectories when ``eps`` is ``None`` (default ``1``).
        eps : torch.Tensor, optional
            Pre-sampled innovation noise of shape ``(*B, T)`` (e.g. ``(B, T)``
            or ``(T,)``). Drawn from :math:`\\mathcal{N}(0, 1)` when ``None``.
        return_z : bool, optional
            If ``True``, return ``(tau, z)``; otherwise return ``tau`` only.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Delay trajectory ``tau`` in frames of shape ``(batch_size, T)`` (or
            ``eps.shape``), and optionally latent trajectory ``z``.
        """
        if isinstance(T, bool) or int(T) != T or T < 1:
            raise ValueError(f"T must be an integer >= 1, got {T!r}")
        T = int(T)

        if eps is None:
            eps_t = torch.randn(
                (int(batch_size), T), device=self.mu_z.device, dtype=self.mu_z.dtype
            )
        else:
            eps_t = (
                eps.to(device=self.mu_z.device, dtype=self.mu_z.dtype)
                if torch.is_tensor(eps)
                else torch.as_tensor(eps, device=self.mu_z.device, dtype=self.mu_z.dtype)
            )
            if eps_t.ndim < 1 or eps_t.shape[-1] != T:
                raise ValueError(
                    f"eps must have trailing dimension T={T}, got shape {tuple(eps_t.shape)}"
                )

        a = self.alpha
        s = self.sigma_z
        s0 = s / torch.sqrt(1.0 - a * a)
        mu = self.mu_z
        one_minus_a_mu = (1.0 - a) * mu

        z_t = mu + s0 * eps_t[..., 0]
        zs = [z_t]
        for t in range(1, T):
            z_t = one_minus_a_mu + a * z_t + s * eps_t[..., t]
            zs.append(z_t)

        z = torch.stack(zs, dim=-1)
        tau = self.z_to_tau(z)
        return (tau, z) if return_z else tau

    def forward(self, T=None, batch_size=1, eps=None, *, return_z=False):
        """Step once when ``T is None``, or sample a length-``T`` trajectory otherwise."""
        if T is None:
            return self.step(batch_size=batch_size, eps=eps, return_z=return_z)
        return self.sample_trajectory(T, batch_size=batch_size, eps=eps, return_z=return_z)

    def kl_divergence(self, m, s):
        """Exact closed-form KL divergence :math:`\\operatorname{KL}(q \\,\\|\\, p)`.

        Computes the exact analytical KL divergence between a factorized
        Gaussian variational posterior
        :math:`q(z_{1:T}) = \\prod_{t=1}^T \\mathcal{N}(z_t;\\, m_t, s_t^2)`
        and this stationary Gaussian AR(1) prior :math:`p(z_{1:T})`:

        .. math::

            \\operatorname{KL}(q \\,\\|\\, p)
            = \\frac{1}{2}\\left[\\log\\frac{v_0}{s_1^2}
              + \\frac{s_1^2 + (m_1 - \\mu_z)^2}{v_0} - 1\\right]
            + \\frac{1}{2}\\sum_{t=2}^T \\left[\\log\\frac{\\sigma_z^2}{s_t^2}
              + \\frac{s_t^2 + \\alpha^2 s_{t-1}^2
                + (m_t - \\mu_z - \\alpha(m_{t-1} - \\mu_z))^2}{\\sigma_z^2}
              - 1\\right],

        where :math:`v_0 = \\sigma_z^2 / (1 - \\alpha^2)`.

        Parameters
        ----------
        m : torch.Tensor
            Variational mean trajectory of shape ``(T,)`` or ``(*B, T)``.
        s : torch.Tensor
            Strictly positive variational std trajectory of the same shape as
            ``m``.

        Returns
        -------
        torch.Tensor
            Scalar KL for 1-D ``(T,)`` input, or shape ``(*B,)`` for batched
            input.
        """
        if not torch.is_tensor(m) or not torch.is_tensor(s):
            raise TypeError("m and s must be torch.Tensors.")
        if m.shape != s.shape or m.ndim < 1 or m.shape[-1] < 1:
            raise ValueError(
                f"m and s must have matching shape (*B, T) with T >= 1, "
                f"got m={tuple(m.shape)}, s={tuple(s.shape)}"
            )
        if torch.any(s <= 0):
            raise ValueError("Variational standard deviation s must be strictly positive.")

        a = self.alpha
        sigma2 = self.sigma_z.pow(2)
        v0 = sigma2 / (1.0 - a.pow(2))

        m0 = m[..., 0]
        s0_sq = s[..., 0].pow(2)
        kl = 0.5 * (torch.log(v0 / s0_sq) + (s0_sq + (m0 - self.mu_z).pow(2)) / v0 - 1.0)

        if m.shape[-1] > 1:
            s_prev_sq = s[..., :-1].pow(2)
            s_curr_sq = s[..., 1:].pow(2)
            diff = (m[..., 1:] - self.mu_z) - a * (m[..., :-1] - self.mu_z)
            kl_trans = 0.5 * (
                torch.log(sigma2 / s_curr_sq)
                + (s_curr_sq + a.pow(2) * s_prev_sq + diff.pow(2)) / sigma2
                - 1.0
            )
            kl = kl + kl_trans.sum(dim=-1)

        return kl


class DMSettlingFilter(nn.Module):
    """Stateful 1st-order exponential actuator settling filter.

    Advances the settled actuator state ``a_t`` of shape ``(B, totalAct)``
    out-of-place via

    .. math::

        a_t = (1 - \\beta)\\, a_{t-1} + \\beta\\, u_t,

    starting from zero initial actuator state :math:`a_{-1} = 0`, with
    learnable global (``per_actuator=False``) or per-actuator
    (``per_actuator=True``) settling rate :math:`\\beta \\in (0, 1]`. When
    ``instantaneous=True`` (the default when ``beta == 1.0``), ``step(u)``
    follows the exact instantaneous limit :math:`a_t = u_t` so pairing with a
    :class:`AI4AO.DeformableMirror` reproduces static ``dm(u_t)`` exactly.

    Parameters
    ----------
    total_act : int
        Number of DM actuators (trailing command dimension ``totalAct``).
    beta : float or torch.Tensor, optional
        Initial settling rate in ``(0, 1]`` (default ``1.0``). A scalar or a
        length-``total_act`` sequence/tensor when ``per_actuator=True``.
    per_actuator : bool, optional
        If ``True``, learn an independent ``_logit_beta`` per actuator
        ``(totalAct,)``; otherwise share a single scalar ``(1,)`` (default).
    instantaneous : bool, optional
        Force exact instantaneous mode (``a_t = u_t``). Defaults to ``True``
        when every element of ``beta`` equals ``1.0`` and ``False`` otherwise.
    dm : DeformableMirror, optional
        Optional DM reference used by :meth:`surface_step` (not registered as a
        child submodule so its parameters are not duplicated).
    device : str or torch.device, optional
        Parameter device.
    dtype : torch.dtype, optional
        Parameter dtype.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Temporal import DMSettlingFilter
    >>> filt = DMSettlingFilter(total_act=4, beta=0.4)
    >>> u = torch.ones(1, 4)
    >>> round(filt.step(u)[0, 0].item(), 6)
    0.4
    >>> round(filt.step(u)[0, 0].item(), 6)
    0.64
    """

    _INSTANT_LOGIT = 20.0

    def __init__(
        self,
        total_act: int,
        beta=1.0,
        *,
        per_actuator: bool = False,
        instantaneous=None,
        dm=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        total_act = int(total_act)
        if total_act < 1:
            raise ValueError(f"total_act must be >= 1, got {total_act}")
        self.total_act = total_act
        self.per_actuator = bool(per_actuator)
        self._dm_holder = (dm,)
        self.state = None

        shape = (total_act,) if self.per_actuator else (1,)
        target_dtype = dtype if dtype is not None else torch.get_default_dtype()
        beta_t = torch.as_tensor(beta, device=device, dtype=target_dtype)
        if beta_t.ndim == 0:
            beta_t = beta_t.expand(shape).clone()
        elif beta_t.shape == shape:
            beta_t = beta_t.clone()
        elif beta_t.numel() == 1:
            beta_t = beta_t.reshape(1).expand(shape).clone()
        else:
            raise ValueError(
                f"beta shape {tuple(beta_t.shape)} incompatible with expected shape {shape}"
            )

        if torch.any(beta_t <= 0.0) or torch.any(beta_t > 1.0):
            raise ValueError("beta must lie in (0, 1].")

        all_one = bool(torch.all(beta_t == 1.0).item())
        if instantaneous is None:
            self.instantaneous = all_one
        else:
            self.instantaneous = bool(instantaneous)

        if self.instantaneous:
            raw = torch.full(shape, self._INSTANT_LOGIT, device=device, dtype=target_dtype)
        else:
            if torch.any(beta_t >= 1.0):
                raise ValueError(
                    "beta must be strictly in (0, 1) when instantaneous=False."
                )
            raw = torch.logit(beta_t)

        self._logit_beta = nn.Parameter(raw)

    @property
    def dm(self):
        """Optional :class:`AI4AO.DeformableMirror` attached for OPD mapping."""
        return self._dm_holder[0]

    @dm.setter
    def dm(self, value):
        self._dm_holder = (value,)

    def _apply(self, fn):
        super()._apply(fn)
        if self.state is not None and torch.is_tensor(self.state):
            self.state = fn(self.state)
        return self

    @property
    def beta(self):
        """Settling rate :math:`\\beta \\in (0, 1]` of shape ``(1,)`` or ``(totalAct,)``."""
        if self.instantaneous:
            return torch.ones_like(self._logit_beta)
        return torch.sigmoid(self._logit_beta)

    @beta.setter
    def beta(self, value):
        shape = self._logit_beta.shape
        val = torch.as_tensor(
            value, device=self._logit_beta.device, dtype=self._logit_beta.dtype
        )
        if val.ndim == 0 or val.numel() == 1:
            val = val.reshape(1).expand(shape).clone()
        elif val.shape != shape:
            raise ValueError(
                f"beta shape {tuple(val.shape)} incompatible with expected shape {shape}"
            )
        if torch.any(val <= 0.0) or torch.any(val > 1.0):
            raise ValueError("beta must lie in (0, 1].")
        if bool(torch.all(val == 1.0).item()):
            self.instantaneous = True
            with torch.no_grad():
                self._logit_beta.fill_(self._INSTANT_LOGIT)
        else:
            if torch.any(val >= 1.0):
                raise ValueError("Mixed beta == 1.0 and beta < 1.0 requires beta in (0, 1).")
            self.instantaneous = False
            with torch.no_grad():
                self._logit_beta.copy_(torch.logit(val))

    def reset(self, state=None):
        """Reset settled actuator state (``None`` resets to zero initial state ``a_{-1} = 0``)."""
        self.state = state
        return self

    def detach_state(self):
        """Detach the current actuator state from the autograd graph."""
        if self.state is not None:
            self.state = self.state.detach()
        return self

    def step(self, u, *, beta=None):
        """Advance actuator state by one frame out-of-place.

        Parameters
        ----------
        u : torch.Tensor
            Target zonal commands of shape ``(B, totalAct)``.
        beta : float or torch.Tensor, optional
            Optional settling-rate override for this frame (e.g. from
            :class:`DMEpochSchedule`).

        Returns
        -------
        torch.Tensor
            Settled actuator state ``a_t`` of shape ``(B, totalAct)``.
        """
        if not torch.is_tensor(u) or u.ndim < 1 or u.shape[-1] != self.total_act:
            raise ValueError(
                f"u must be a tensor with trailing dim {self.total_act}, "
                f"got {tuple(u.shape) if torch.is_tensor(u) else type(u).__name__}"
            )

        if beta is None and self.instantaneous:
            a_next = u
            self.state = a_next
            return a_next

        if beta is None:
            b = self.beta.to(device=u.device, dtype=u.dtype)
        else:
            b = (
                beta.to(device=u.device, dtype=u.dtype)
                if torch.is_tensor(beta)
                else torch.as_tensor(beta, device=u.device, dtype=u.dtype)
            )

        if self.state is None:
            a_next = b * u
        else:
            a_next = (1.0 - b) * self.state + b * u

        self.state = a_next
        return a_next

    def surface_step(self, u, dm=None, *, beta=None):
        """Step the actuator state and map it through ``dm`` to OPD ``(B, Nres, Nres)`` in meters."""
        target_dm = self.dm if dm is None else dm
        if target_dm is None:
            raise ValueError("surface_step requires a DeformableMirror via dm= or construction.")
        a_t = self.step(u, beta=beta)
        return target_dm(a_t)

    def unroll(self, u_seq, dm=None, *, beta=None):
        """Unroll the settling filter over a command sequence ``(B, T, totalAct)``.

        Parameters
        ----------
        u_seq : torch.Tensor
            Command sequence of shape ``(B, T, totalAct)``.
        dm : DeformableMirror, optional
            If provided (or attached at construction), maps settled actuator
            states to OPD surfaces ``(B, T, Nres, Nres)`` in meters.
        beta : float or torch.Tensor, optional
            Optional constant or per-step ``(T,)`` / ``(T, totalAct)`` settling
            rate override.

        Returns
        -------
        torch.Tensor
            Settled commands ``(B, T, totalAct)`` or OPD surfaces
            ``(B, T, Nres, Nres)`` in meters when a DM is supplied.
        """
        if not torch.is_tensor(u_seq) or u_seq.ndim != 3 or u_seq.shape[-1] != self.total_act:
            raise ValueError(
                f"u_seq must have shape (B, T, {self.total_act}), "
                f"got {tuple(u_seq.shape) if torch.is_tensor(u_seq) else type(u_seq).__name__}"
            )
        B, T, _ = u_seq.shape
        if beta is not None and torch.is_tensor(beta) and beta.ndim >= 1 and beta.shape[0] == T and (
            beta.ndim == 2 or (beta.ndim == 1 and T != self.total_act)
        ):
            step_betas = [beta[t] for t in range(T)]
        else:
            step_betas = [beta] * T

        settled = torch.stack([self.step(u_seq[:, t], beta=step_betas[t]) for t in range(T)], dim=1)
        target_dm = self.dm if dm is None else dm
        if target_dm is None:
            return settled
        surfaces = target_dm(settled.reshape(B * T, self.total_act))
        return surfaces.reshape(B, T, *surfaces.shape[1:])

    def forward(self, u, dm=None, *, beta=None):
        """Step ``(B, totalAct)`` or unroll ``(B, T, totalAct)`` commands.

        Maps through ``dm`` (or ``self.dm``) to OPD surfaces in meters when a
        DM is provided; otherwise returns settled actuator states.
        """
        if u.ndim == 3:
            return self.unroll(u, dm=dm, beta=beta)
        target_dm = self.dm if dm is None else dm
        if target_dm is not None:
            return self.surface_step(u, dm=target_dm, beta=beta)
        return self.step(u, beta=beta)


class DMEpochSchedule(nn.Module):
    """Piecewise-constant epoch parameterization of time-varying DM physics.

    Stores ``K`` epoch states for any selected subset of DM parameters in the
    DM's native scaled parameter space (``rotationAngle``, ``grid_shift`` or
    ``shiftX``/``shiftY``, ``radialScaling``, ``tangentialScaling``,
    ``anamorphosisAngle``, ``sign``, ``moffatParameter``, ``mechCoupling``, and
    settling ``beta``). Evaluating an epoch calls ``dm.MakeZonalModes()``
    **once** to build ``IF_k`` ``(totalAct, Nres, Nres)`` in meters per unit
    command on the active autograd graph without mutating ``dm``'s own
    parameters, so all frames in epoch ``k`` share a single influence-function
    build.

    Post-fit continuous evaluation via :meth:`at_time` applies
    :func:`catmull_rom_interp` across ``epoch_times`` and maps back to physical
    units (``deg``, ``m``, ``%``).

    Parameters
    ----------
    dm : DeformableMirror
        Underlying DM providing grid geometry, pupil, flip flags, and
        ``MakeZonalModes()`` (held by reference, not registered as a submodule).
    num_epochs : int
        Number of piecewise-constant epochs ``K >= 1``.
    active_params : sequence of str, optional
        Subset of parameter names to optimize per epoch. Defaults to
        ``("rotationAngle", "shiftX", "shiftY", "radialScaling",
        "tangentialScaling", "anamorphosisAngle", "mechCoupling", "beta")``.
    epoch_times : sequence or torch.Tensor, optional
        Strictly increasing epoch center timestamps of length ``K`` (in seconds
        or frames). Derived from ``epoch_edges`` if omitted, or defaults to
        ``0, 1, ..., K - 1``.
    epoch_edges : sequence or torch.Tensor, optional
        Optional strictly increasing epoch boundary timestamps of length
        ``K + 1``.
    init_beta : float, optional
        Initial settling rate in ``(0, 1)`` when ``"beta"`` is active
        (default ``0.8``).
    per_actuator : bool, optional
        Whether ``sign`` / ``moffatParameter`` / ``mechCoupling`` are stored
        per actuator ``(K, totalAct)`` or globally tied ``(K, 1)``. Defaults to
        ``dm.per_actuator_calibration``.
    per_actuator_beta : bool, optional
        Whether ``beta`` is stored per actuator ``(K, totalAct)`` or globally
        ``(K, 1)`` (default ``False``).

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import DeformableMirror
    >>> from AI4AO.Temporal import DMEpochSchedule
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> dm = DeformableMirror(p.WFSParams, p.DMParams, "cpu").eval()
    Total number of actuators: 101
    Total number of actuators: 101
    >>> sched = DMEpochSchedule(
    ...     dm, num_epochs=4, active_params=("rotationAngle",),
    ...     epoch_times=[5.0, 15.0, 25.0, 35.0],
    ... )
    >>> _ = sched.set_epoch_values("rotationAngle", [0.0, 1.0, 2.0, 3.0])
    >>> round(sched.at_time(20.0)["rotationAngle"].item(), 6)
    1.5
    """

    VALID_PARAMS = (
        "rotationAngle",
        "grid_shift",
        "shiftX",
        "shiftY",
        "radialScaling",
        "tangentialScaling",
        "anamorphosisAngle",
        "sign",
        "moffatParameter",
        "mechCoupling",
        "beta",
    )
    DEFAULT_ACTIVE_PARAMS = (
        "rotationAngle",
        "shiftX",
        "shiftY",
        "radialScaling",
        "tangentialScaling",
        "anamorphosisAngle",
        "mechCoupling",
        "beta",
    )
    _PER_ACT_PARAMS = ("sign", "moffatParameter", "mechCoupling")

    def __init__(
        self,
        dm,
        num_epochs: int,
        active_params=None,
        *,
        epoch_times=None,
        epoch_edges=None,
        init_beta: float = 0.8,
        per_actuator=None,
        per_actuator_beta: bool = False,
    ):
        super().__init__()
        if isinstance(num_epochs, bool) or int(num_epochs) != num_epochs or num_epochs < 1:
            raise ValueError(f"num_epochs must be an integer >= 1, got {num_epochs!r}")
        K = int(num_epochs)
        self.num_epochs = K
        self._dm_holder = (dm,)
        self.total_act = int(dm.totalAct.item())
        self.per_actuator = (
            bool(dm.per_actuator_calibration) if per_actuator is None else bool(per_actuator)
        )
        self.per_actuator_beta = bool(per_actuator_beta)

        active = tuple(self.DEFAULT_ACTIVE_PARAMS if active_params is None else active_params)
        unknown = [p for p in active if p not in self.VALID_PARAMS]
        if unknown:
            raise ValueError(f"Unknown DM epoch parameter(s): {unknown}. Valid: {self.VALID_PARAMS}")
        if "grid_shift" in active and ("shiftX" in active or "shiftY" in active):
            raise ValueError("Specify either 'grid_shift' or 'shiftX'/'shiftY', not both.")
        # Preserve caller order, deduplicated
        self.active_params = tuple(dict.fromkeys(active))

        dtype = dm._dtype
        device = dm.device

        if epoch_edges is not None:
            edges = torch.as_tensor(epoch_edges, device=device, dtype=dtype).reshape(-1)
            if edges.shape[0] != K + 1:
                raise ValueError(f"epoch_edges must have length K + 1 = {K + 1}, got {edges.shape[0]}")
            if torch.any(edges[1:] <= edges[:-1]):
                raise ValueError("epoch_edges must be strictly increasing.")
            self.epoch_edges = edges
        else:
            self.epoch_edges = None

        if epoch_times is not None:
            times = torch.as_tensor(epoch_times, device=device, dtype=dtype).reshape(-1)
            if times.shape[0] != K:
                raise ValueError(f"epoch_times must have length K = {K}, got {times.shape[0]}")
            if K > 1 and torch.any(times[1:] <= times[:-1]):
                raise ValueError("epoch_times must be strictly increasing.")
            self.epoch_times = times
        elif self.epoch_edges is not None:
            self.epoch_times = 0.5 * (self.epoch_edges[:-1] + self.epoch_edges[1:])
        else:
            self.epoch_times = torch.arange(K, device=device, dtype=dtype)

        if not (0.0 < init_beta < 1.0):
            raise ValueError(f"init_beta must lie strictly in (0, 1), got {init_beta}")

        params = nn.ParameterDict()
        for name in self.active_params:
            if name == "rotationAngle":
                base = dm._rotationAngle.detach().clone().reshape(1)
            elif name == "anamorphosisAngle":
                base = dm._anamorphosisAngle.detach().clone().reshape(1)
            elif name == "radialScaling":
                base = dm._radialScaling.detach().clone().reshape(1)
            elif name == "tangentialScaling":
                base = dm._tangentialScaling.detach().clone().reshape(1)
            elif name == "grid_shift":
                base = dm._grid_shift.detach().clone()  # (1, 2, 1, 1)
            elif name == "shiftX":
                base = dm._grid_shift.detach()[:, 0, 0, 0].clone().reshape(1)
            elif name == "shiftY":
                base = dm._grid_shift.detach()[:, 1, 0, 0].clone().reshape(1)
            elif name in self._PER_ACT_PARAMS:
                raw_dm = getattr(dm, f"_{name}").detach()
                if self.per_actuator:
                    base = raw_dm.clone().reshape(self.total_act)
                else:
                    base = raw_dm.mean().reshape(1).clone()
            elif name == "beta":
                logit_b = math.log(init_beta / (1.0 - init_beta))
                b_shape = (self.total_act,) if self.per_actuator_beta else (1,)
                base = torch.full(b_shape, logit_b, device=device, dtype=dtype)
            else:  # pragma: no cover - guarded by VALID_PARAMS check
                raise ValueError(name)

            stacked = base.unsqueeze(0).expand(K, *base.shape).clone()
            params[name] = nn.Parameter(stacked)

        self.epoch_params = params

    @property
    def dm(self):
        """Underlying :class:`AI4AO.DeformableMirror` reference."""
        return self._dm_holder[0]

    def _apply(self, fn):
        super()._apply(fn)
        if hasattr(self, "epoch_times") and torch.is_tensor(self.epoch_times):
            self.epoch_times = fn(self.epoch_times)
        if getattr(self, "epoch_edges", None) is not None and torch.is_tensor(self.epoch_edges):
            self.epoch_edges = fn(self.epoch_edges)
        return self

    def _to_raw(self, name: str, physical):
        """Convert physical-unit tensor/values for ``name`` to DM native scaled space."""
        dm = self.dm
        ref = self.epoch_params[name]
        val = torch.as_tensor(physical, device=ref.device, dtype=ref.dtype)
        if name in ("rotationAngle", "anamorphosisAngle"):
            return val / 180.0
        if name in ("radialScaling", "tangentialScaling"):
            # physical is % of diameter; raw = (pct / 100) * 10 = pct / 10
            return val / 10.0
        if name in ("shiftX", "shiftY"):
            # physical is meters; pixel shift = m * Nres / D; raw = px / 5.0
            return val * (dm.Nres / dm.D) / 5.0
        if name == "grid_shift":
            # physical pixel shift (1, 2, 1, 1) -> raw = px / 5.0
            return val / 5.0
        if name == "sign":
            return val / 1e-6
        if name == "moffatParameter":
            if torch.any(val <= 0):
                raise ValueError("moffatParameter must be strictly positive.")
            return torch.log(val)
        if name in ("mechCoupling", "beta"):
            if torch.any(val <= 0) or torch.any(val >= 1):
                raise ValueError(f"{name} must lie strictly in (0, 1).")
            return torch.logit(val)
        raise ValueError(f"Unknown parameter name {name!r}")

    def _to_physical(self, name: str, raw):
        """Convert DM native scaled tensor ``raw`` back to physical units."""
        dm = self.dm
        if name in ("rotationAngle", "anamorphosisAngle"):
            return raw * 180.0
        if name in ("radialScaling", "tangentialScaling"):
            return raw * 10.0  # % of diameter
        if name in ("shiftX", "shiftY"):
            return raw * (5.0 * dm.D / dm.Nres)  # meters
        if name == "grid_shift":
            return raw * 5.0  # pupil pixels
        if name == "sign":
            return raw * 1e-6  # meters
        if name == "moffatParameter":
            return torch.exp(raw)
        if name in ("mechCoupling", "beta"):
            return torch.sigmoid(raw)
        raise ValueError(f"Unknown parameter name {name!r}")

    def set_epoch_values(self, name: str, values):
        """Set physical-unit epoch values for active parameter ``name`` under ``no_grad``."""
        if name not in self.epoch_params:
            raise KeyError(f"Parameter {name!r} is not active in this DMEpochSchedule.")
        param = self.epoch_params[name]
        raw = self._to_raw(name, values)
        if raw.shape == (self.num_epochs,) and param.ndim == 2 and param.shape[1] == 1:
            raw = raw.unsqueeze(-1)
        elif raw.shape == (self.num_epochs,) and param.ndim == 2:
            raw = raw.unsqueeze(-1).expand_as(param)
        elif raw.ndim == 0:
            raw = raw.expand_as(param)
        elif raw.shape != param.shape:
            raw = torch.broadcast_to(raw, param.shape)
        with torch.no_grad():
            param.copy_(raw)
        return self

    def get_epoch_values(self, name: str, k=None):
        """Return physical-unit tensor for active parameter ``name`` (all epochs or epoch ``k``)."""
        if name not in self.epoch_params:
            raise KeyError(f"Parameter {name!r} is not active in this DMEpochSchedule.")
        raw = self.epoch_params[name] if k is None else self.epoch_params[name][k]
        phys = self._to_physical(name, raw)
        if phys.ndim >= 1 and phys.shape[-1] == 1 and name != "grid_shift":
            phys = phys.squeeze(-1)
        return phys

    def epoch_beta(self, k: int):
        """Return epoch ``k``'s settling rate ``beta`` in ``(0, 1)``, or ``None`` if inactive."""
        if "beta" not in self.epoch_params:
            return None
        return torch.sigmoid(self.epoch_params["beta"][k])

    def _epoch_dm_overrides(self, k: int):
        """Map DM raw parameter names to epoch ``k``'s differentiable slices."""
        dm = self.dm
        overrides = {}
        for name in ("rotationAngle", "anamorphosisAngle", "radialScaling", "tangentialScaling"):
            if name in self.epoch_params:
                overrides[f"_{name}"] = self.epoch_params[name][k]

        if "grid_shift" in self.epoch_params:
            overrides["_grid_shift"] = self.epoch_params["grid_shift"][k]
        elif "shiftX" in self.epoch_params or "shiftY" in self.epoch_params:
            base = dm._grid_shift.detach()
            sx = (
                self.epoch_params["shiftX"][k].reshape(1)
                if "shiftX" in self.epoch_params
                else base[:, 0, 0, 0]
            )
            sy = (
                self.epoch_params["shiftY"][k].reshape(1)
                if "shiftY" in self.epoch_params
                else base[:, 1, 0, 0]
            )
            overrides["_grid_shift"] = torch.stack((sx, sy), dim=1).view(1, 2, 1, 1)

        for name in self._PER_ACT_PARAMS:
            if name in self.epoch_params:
                slice_k = self.epoch_params[name][k]
                if slice_k.shape == (1,):
                    slice_k = slice_k.expand(self.total_act)
                overrides[f"_{name}"] = slice_k
        return overrides

    def build_epoch_if(self, k: int):
        """Build epoch ``k``'s influence functions ``IF_k`` ``(totalAct, Nres, Nres)`` once.

        Temporarily binds epoch ``k``'s raw parameter slices into ``self.dm``,
        invokes ``self.dm.MakeZonalModes()`` once on the active autograd graph,
        and restores ``self.dm`` without mutating its own parameters or cached
        ``IF``.
        """
        if not (0 <= k < self.num_epochs):
            raise IndexError(f"Epoch index {k} out of range for K={self.num_epochs}.")
        dm = self.dm
        overrides = self._epoch_dm_overrides(k)
        saved_params = {key: dm._parameters[key] for key in overrides}
        saved_if = dm.IF
        saved_per_act = dm._per_actuator_calibration
        try:
            for key, tensor in overrides.items():
                dm._parameters[key] = tensor
            dm._per_actuator_calibration = self.per_actuator
            dm.MakeZonalModes()
            if_k = dm.IF
        finally:
            for key, orig in saved_params.items():
                dm._parameters[key] = orig
            dm._per_actuator_calibration = saved_per_act
            dm.IF = saved_if
        return if_k

    def forward_epoch(self, k: int, a_epoch, *, IF_k=None):
        """Map settled actuator commands ``(..., totalAct)`` in epoch ``k`` to OPD ``(..., Nres, Nres)`` in meters."""
        if IF_k is None:
            IF_k = self.build_epoch_if(k)
        return torch.einsum("...c,cwh->...wh", a_epoch, IF_k)

    def forward(self, k: int, a_epoch):
        """Alias for :meth:`forward_epoch`."""
        return self.forward_epoch(k, a_epoch)

    def apply_to_dm(self, k: int):
        """Copy epoch ``k``'s active parameters onto ``self.dm`` under ``no_grad`` and rebuild ``IF``."""
        if not (0 <= k < self.num_epochs):
            raise IndexError(f"Epoch index {k} out of range for K={self.num_epochs}.")
        dm = self.dm
        overrides = self._epoch_dm_overrides(k)
        with torch.no_grad():
            for key, tensor in overrides.items():
                dm._parameters[key].copy_(tensor.detach())
            dm._per_actuator_calibration = self.per_actuator
            dm.MakeZonalModes()
        return dm

    def prior_loss(self, weights=None):
        """Random-walk smoothness penalty across adjacent epochs in native scaled space.

        .. math::

            \\mathcal{R}_{\\mathrm{rw}}
            = \\sum_{\\text{name}} w_{\\text{name}}
              \\sum_{k=1}^{K-1} \\|\\tilde{\\theta}_{k,\\text{name}}
              - \\tilde{\\theta}_{k-1,\\text{name}}\\|^2.
        """
        ref = next(iter(self.epoch_params.values()), None)
        if ref is None:
            return torch.zeros((), device=self.epoch_times.device, dtype=self.epoch_times.dtype)
        loss = torch.zeros((), device=ref.device, dtype=ref.dtype)
        if self.num_epochs <= 1:
            return loss
        weights = {} if weights is None else weights
        for name, param in self.epoch_params.items():
            w = float(weights.get(name, 1.0))
            if w != 0.0:
                diff = param[1:] - param[:-1]
                loss = loss + w * diff.pow(2).sum()
        return loss

    def at_time(self, t, params=None):
        """Evaluate :math:`C^1` Catmull-Rom parameter trajectories at continuous time(s) ``t``.

        Parameters
        ----------
        t : float or torch.Tensor
            Scalar or tensor of timestamps in the same units as ``epoch_times``.
            Timestamps outside ``[epoch_times[0], epoch_times[-1]]`` are clamped
            to the boundary epochs.
        params : sequence of str, optional
            Subset of active parameter names to evaluate (defaults to all
            ``active_params``).

        Returns
        -------
        dict[str, torch.Tensor]
            Mapping from parameter name to interpolated physical-unit tensor
            (``deg`` for angles, ``m`` for shifts and ``sign``, ``%`` for
            radial/tangential scalings, ``(0, 1)`` for ``mechCoupling``/``beta``).
        """
        times = self.epoch_times
        t_tensor = (
            t.to(device=times.device, dtype=times.dtype)
            if torch.is_tensor(t)
            else torch.as_tensor(t, device=times.device, dtype=times.dtype)
        )
        is_scalar = t_tensor.ndim == 0

        if self.num_epochs == 1:
            pos = torch.zeros_like(t_tensor)
        else:
            t_clamped = t_tensor.clamp(min=times[0], max=times[-1])
            flat = t_clamped.reshape(-1)
            j = (torch.searchsorted(times, flat, right=True) - 1).clamp(0, self.num_epochs - 2)
            t0 = times[j]
            t1 = times[j + 1]
            pos = (j.to(times.dtype) + (flat - t0) / (t1 - t0)).reshape(t_tensor.shape)

        names = self.active_params if params is None else tuple(params)
        result = {}
        for name in names:
            if name not in self.epoch_params:
                raise KeyError(f"Parameter {name!r} is not active in this DMEpochSchedule.")
            raw_interp = catmull_rom_interp(self.epoch_params[name], pos, dim=0)
            phys = self._to_physical(name, raw_interp)
            if name == "grid_shift":
                # (..., 1, 2, 1, 1) -> (..., 2) in pixels, plus shiftX/shiftY in meters
                gs_px = phys.squeeze(-1).squeeze(-1).squeeze(-2)
                result["grid_shift"] = gs_px
                scale_m = self.dm.D / self.dm.Nres
                result["shiftX"] = gs_px[..., 0] * scale_m
                result["shiftY"] = gs_px[..., 1] * scale_m
            else:
                if phys.ndim >= 1 and phys.shape[-1] == 1:
                    phys = phys.squeeze(-1)
                if is_scalar and phys.ndim == 1 and phys.shape[0] == 1:
                    phys = phys.squeeze(0)
                result[name] = phys
        return result


__all__ = [
    "catmull_rom_weights",
    "catmull_rom_interp",
    "DifferentiableDelayLine",
    "MeanRevertingDelay",
    "DMSettlingFilter",
    "DMEpochSchedule",
]
