"""Differentiable temporal primitives for adaptive optics digital twins.

Provides :math:`C^1`-smooth fractional subsystem delay lines
(:func:`catmull_rom_weights`, :func:`catmull_rom_interp`,
:class:`DifferentiableDelayLine`) and reparameterized mean-reverting stochastic
latency processes (:class:`MeanRevertingDelay`). All operations are out-of-place
and preserve ``float64`` precision for ``torch.autograd.gradcheck``.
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


__all__ = [
    "catmull_rom_weights",
    "catmull_rom_interp",
    "DifferentiableDelayLine",
    "MeanRevertingDelay",
]
