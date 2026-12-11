"""Differentiable temporal primitives for adaptive optics digital twins.

Provides continuous-time event-driven Zero-Order-Hold (ZOH) deformable mirror
dynamics (:class:`MarkovZOHActuatorEngine`, :class:`ZOHExposureOutput`),
causal CACAO latest-frame-wins stochastic RTC latency with exact :math:`O(T)`
tridiagonal Markov Gaussian KL divergence (:class:`DropStaleRTCDelay`),
phantom-knot Catmull-Rom interpolation (:func:`catmull_rom_weights`,
:func:`catmull_rom_interp`), and physical-time :math:`C^1` non-uniform cubic
Hermite epoch schedules with 1st-order tangent influence-function interpolation
(:class:`DMEpochSchedule`). All operations are out-of-place, avoid on-device
``float64`` allocations when driven by ``float32`` inputs (Apple Silicon MPS
safe), and preserve exact ``float64`` precision for ``torch.autograd.gradcheck``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch  # type: ignore[import]
import torch.autograd.forward_ad as fwAD  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]


def _inv_softplus(y: float) -> float:
    """Stable inverse of ``softplus(x) = log(1 + exp(x))`` for ``y > 0``."""
    if y <= 0.0:
        raise ValueError(f"inv_softplus requires y > 0, got {y}")
    if y > 20.0:
        return y + math.log(-math.expm1(-y))
    return math.log(math.expm1(y))


def _phi1(x: torch.Tensor) -> torch.Tensor:
    """Smooth Taylor-safe ``(1 - exp(-x)) / x = -expm1(-x) / x`` for ``x >= 0``."""
    small = x.abs() < 1e-2
    x_s = torch.where(small, x, torch.zeros_like(x))
    x_m = torch.where(small, torch.ones_like(x), x)
    taylor = 1.0 - x_s * (
        0.5
        - x_s * (
            1.0 / 6.0
            - x_s * (
                1.0 / 24.0
                - x_s * (
                    1.0 / 120.0
                    - x_s * (1.0 / 720.0 - x_s / 5040.0)
                )
            )
        )
    )
    exact = -torch.expm1(-x_m) / x_m
    return torch.where(small, taylor, exact)


def _exp_ce_2nd(t: torch.Tensor, sigma: torch.Tensor, q: torch.Tensor):
    """Overflow-free, branch-smooth ``(exp(-sigma*t)*C(t; q), exp(-sigma*t)*E(t; q))``.

    Evaluates the fundamental 2nd-order solutions uniformly across underdamped
    (``q > 0``), near-critical (``|q * t^2| < 1e-2`` Taylor blend), and
    overdamped (``q < 0``) regimes with ``< 1e-18`` error at branch boundaries.
    """
    w = q * (t * t)
    near_crit = w.abs() < 1e-2
    under = (~near_crit) & (w > 0.0)
    over = (~near_crit) & (w < 0.0)

    w_s = torch.where(near_crit, w, torch.zeros_like(w))
    c_taylor = 1.0 - w_s * (
        0.5
        - w_s * (
            1.0 / 24.0
            - w_s * (1.0 / 720.0 - w_s * (1.0 / 40320.0 - w_s / 3628800.0))
        )
    )
    e_taylor = t * (
        1.0
        - w_s * (
            1.0 / 6.0
            - w_s * (
                1.0 / 120.0
                - w_s * (1.0 / 5040.0 - w_s * (1.0 / 362880.0 - w_s / 39916800.0))
            )
        )
    )
    decay_t = torch.exp(-sigma * t)
    ec_crit = decay_t * c_taylor
    ee_crit = decay_t * e_taylor

    q_pos = torch.where(under, q, torch.ones_like(q))
    wd = torch.sqrt(q_pos)
    wd_t = wd * t
    ec_under = decay_t * torch.cos(wd_t)
    ee_under = decay_t * torch.sin(wd_t) / wd

    q_neg = torch.where(over, -q, torch.ones_like(q))
    beta = torch.sqrt(q_neg)
    s_minus_b = torch.where(over, sigma - beta, torch.ones_like(sigma))
    s_plus_b = torch.where(over, sigma + beta, torch.ones_like(sigma))
    e1 = torch.exp(-s_minus_b * t)
    e2 = torch.exp(-s_plus_b * t)
    ec_over = 0.5 * (e1 + e2)
    ee_over = 0.5 * e1 * (-torch.expm1(-2.0 * beta * t)) / beta

    ec = torch.where(near_crit, ec_crit, torch.where(under, ec_under, ec_over))
    ee = torch.where(near_crit, ee_crit, torch.where(under, ee_under, ee_over))
    return ec, ee


def _gl_unit_nodes(n_nodes: int, *, device, dtype) -> torch.Tensor:
    """Return ``n_nodes`` Gauss-Legendre quadrature nodes mapped onto ``[0, 1]``."""
    nodes, _ = np.polynomial.legendre.leggauss(int(n_nodes))
    fracs = 0.5 * (nodes + 1.0)
    return torch.tensor(fracs, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Catmull-Rom interpolation (with linear phantom boundary knots)
# ---------------------------------------------------------------------------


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
    >>> from AI4AO.Temporal import catmull_rom_weights
    >>> [round(v, 4) + 0.0 for v in catmull_rom_weights(0.0).tolist()]
    [0.0, 1.0, 0.0, 0.0]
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

    Uses linear phantom boundary extrapolation
    :math:`x_{-1} = 2 x_0 - x_1` and :math:`x_L = 2 x_{L-1} - x_{L-2}`,
    reproducing linear ramps identically across the full domain ``[0, L - 1]``,
    matching discrete knots exactly, and preserving :math:`C^1` smoothness across
    interior integer knot boundaries.

    Parameters
    ----------
    values : torch.Tensor
        Source tensor of shape ``(*lead, L, *trail)`` with ``L = values.shape[dim]``.
    positions : float or torch.Tensor
        Continuous index coordinate(s) in ``[0, L - 1]``.
    dim : int, optional
        Axis of ``values`` to interpolate along (default ``1``).

    Returns
    -------
    torch.Tensor
        Interpolated tensor with ``dim`` contracted out (or replaced by ``*Q``
        when ``dim == 0`` and ``positions`` is non-scalar).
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

    # Linear phantom boundary knots: x_{-1} = 2*x_0 - x_1, x_L = 2*x_{L-1} - x_{L-2}
    v_left = (2.0 * values.select(d, 0) - values.select(d, 1)).unsqueeze(d)
    v_right = (2.0 * values.select(d, L - 1) - values.select(d, L - 2)).unsqueeze(d)
    padded = torch.cat((v_left, values, v_right), dim=d)  # length L + 2 along dim d

    k = torch.floor(pos.detach()).long().clamp(0, L - 2)
    u = pos - k.to(pos.dtype)
    w = catmull_rom_weights(u)  # (*pos_shape, 4)

    # In padded coordinates, original knot m sits at index m + 1
    i_m1 = k
    i_0 = k + 1
    i_1 = k + 2
    i_2 = k + 3

    if pos.ndim == 0:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=0)  # (4,)
        taps = torch.index_select(padded, d, idx)  # (*lead, 4, *trail)
        w_view = w.view(*([1] * d), 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=d)

    if d == 0:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=-1)  # (*Q, 4)
        taps = padded[idx]  # (*Q, 4, *trail)
        w_view = w.view(*pos.shape, 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=pos.ndim)

    if pos.shape == lead_shape:
        idx = torch.stack((i_m1, i_0, i_1, i_2), dim=-1)  # (*lead, 4)
        idx_exp = idx.view(*lead_shape, 4, *([1] * len(trail_shape))).expand(
            *lead_shape, 4, *trail_shape
        )
        taps = torch.gather(padded, d, idx_exp)  # (*lead, 4, *trail)
        w_view = w.view(*lead_shape, 4, *([1] * len(trail_shape)))
        return (taps * w_view).sum(dim=d)

    raise ValueError(
        f"Incompatible positions shape {tuple(pos.shape)} for values shape {tuple(values.shape)} at dim={d}."
    )


# ---------------------------------------------------------------------------
# Continuous-time event-driven Markov ZOH deformable mirror dynamics
# ---------------------------------------------------------------------------


class ZOHExposureOutput(NamedTuple):
    """Triple output emitted by :class:`MarkovZOHActuatorEngine`.

    Attributes
    ----------
    a_exp_mean : torch.Tensor
        Exact analytical exposure-averaged effective actuator state
        :math:`\\bar{a}_k = \\frac{1}{d_{\\text{exp}}} \\int_{\\mathcal{W}_k} a_{\\text{eff}}(t)\\,dt`.
    a_exp_var : torch.Tensor
        Exact analytical intra-exposure actuator variance
        :math:`\\sigma_{\\text{intra}, k}^2 = \\frac{1}{d_{\\text{exp}}} \\int_{\\mathcal{W}_k} (a_{\\text{eff}}(t) - \\bar{a}_k)^2\\,dt`.
    a_nodes : torch.Tensor or None
        Exact instantaneous :math:`a_{\\text{eff}}(t_{k,q})` evaluated at ``Q``
        sub-exposure quadrature timestamps when ``n_nodes`` or ``node_fracs`` is
        requested; ``None`` otherwise.
    """

    a_exp_mean: torch.Tensor
    a_exp_var: torch.Tensor
    a_nodes: torch.Tensor | None = None


class _ZOHState(NamedTuple):
    """Internal continuous boundary state of :class:`MarkovZOHActuatorEngine`."""

    a_fast: torch.Tensor
    v_fast: torch.Tensor | None  # None when order == 1
    creep: torch.Tensor | None   # (B, P, totalAct) or None when n_creep == 0


class MarkovZOHActuatorEngine(nn.Module):
    """Event-driven continuous-time Markov Zero-Order-Hold (ZOH) actuator ODE engine.

    Advances continuous actuator states of shape ``(B, totalAct)`` across DAC
    command arrival timestamps :math:`A_n` (in frames) in :math:`O(1)` recurrent
    boundary state, supporting:

    - **1st-order fast mode** (``order=1``, default):
      :math:`\\tau_{\\text{rise}}\\dot{a}_{\\text{fast}} + a_{\\text{fast}} = u(t)`
      with :math:`\\tau_{\\text{rise}} \\ge 0` (including the exact instantaneous
      limit :math:`\\tau_{\\text{rise}} = 0`), globally tied or per-actuator.
    - **2nd-order membrane resonance** (``order=2``):
      :math:`\\ddot{a}_{\\text{fast}} + 2\\zeta\\omega_0\\dot{a}_{\\text{fast}} + \\omega_0^2 a_{\\text{fast}} = \\omega_0^2 u(t)`
      with :math:`\\omega_0 > 0` (``rad/frame``) and :math:`\\zeta > 0`, evaluated
      with exact closed-form state transitions and analytical 1st/2nd moment
      integrals across underdamped, critically damped, and overdamped regimes.
    - **Prony viscoelastic elastomer creep** (``n_creep = P >= 0``):
      :math:`P` decoupled slow modes :math:`\\tau_p\\dot{c}_p + c_p = u(t)`
      forming :math:`a_{\\text{eff}}(t) = a_{\\text{fast}}(t) + \\sum_{p=1}^P \\alpha_p c_p(t)`.

    Events are applied in chronological order of ascending arrival timestamp
    :math:`A_i` (breaking ties by dispatch index :math:`i`) using the smooth
    CACAO preemption rule :math:`u_{\\text{held}} \\leftarrow g_i u_i + (1 - g_i) u_{\\text{held}}`.
    Frame index ``t = 0, 1, ...`` integrates over exposure window
    :math:`\\mathcal{W}_t(\\Delta\\tau) = [t + 1 - d_{\\text{exp}} - \\Delta\\tau,\\; t + 1 - \\Delta\\tau]`.

    Parameters
    ----------
    total_act : int
        Number of DM actuators (``totalAct``).
    order : int, optional
        Fast actuator ODE order: ``1`` (default) or ``2``.
    tau_rise : float or torch.Tensor, optional
        Initial 1st-order rise time in frames (``>= tau_rise_min``, default ``0.0``).
        Ignored when ``order == 2``.
    tau_rise_min : float, optional
        Lower floor for learnable ``tau_rise`` when ``order == 1`` (default ``0.0``).
    instantaneous : bool, optional
        Force exact instantaneous fast mode (``a_fast(t) = u_held(t)``). Defaults
        to ``True`` when ``order == 1``, ``tau_rise == 0.0``, and ``tau_rise_min == 0.0``.
    per_actuator : bool, optional
        Learn independent fast dynamic parameters per actuator ``(totalAct,)``
        instead of a shared scalar ``(1,)`` (default ``False``).
    omega_0 : float or torch.Tensor, optional
        Initial 2nd-order natural frequency in ``rad/frame`` (``> 0``, default ``2.4``).
    zeta : float or torch.Tensor, optional
        Initial 2nd-order damping ratio (``> 0``, default ``0.7``).
    n_creep : int, optional
        Number of Prony creep terms ``P >= 0``. Inferred from ``creep_alphas``
        when ``creep_alphas`` is provided and ``n_creep == 0``.
    creep_alphas : sequence or torch.Tensor, optional
        Initial Prony creep amplitudes :math:`\\alpha_p > 0` of length ``P``.
    creep_taus : sequence or torch.Tensor, optional
        Initial Prony creep time constants :math:`\\tau_p > 0` in frames of length ``P``.
    d_exp : float, optional
        Default exposure fraction in ``(0, 1]`` frames (default ``1.0``).
    preempt_sharpness : float, optional
        Optional default CACAO preemption sigmoid sharpness :math:`\\eta > 0`.
        When set and ``preemption`` is not explicitly supplied to :meth:`unroll`
        or :meth:`step`, updates smooth latest-frame-wins gates
        :math:`g_m \\leftarrow g_m \\operatorname{sigmoid}(\\eta(A_n - A_m))`
        live across in-flight pending commands and newly dispatched commands.
    max_lag_horizon : int, optional
        Number of past integer-frame boundary snapshots retained for streaming
        or chunked ``lag_offsets > 0`` queries (default ``4``).
    dm : DeformableMirror, optional
        Optional DM reference for :meth:`surface_step` / :meth:`opd_from_exposure`
        (not registered as a submodule).
    device : str or torch.device, optional
        Device for learnable parameters.
    dtype : torch.dtype, optional
        Floating-point dtype for learnable parameters.
    """

    _POS_EPS = 1e-6

    def __init__(
        self,
        total_act: int,
        *,
        order: int = 1,
        tau_rise=0.0,
        tau_rise_min: float = 0.0,
        instantaneous: bool | None = None,
        per_actuator: bool = False,
        omega_0=2.4,
        zeta=0.7,
        n_creep: int = 0,
        creep_alphas=None,
        creep_taus=None,
        d_exp: float = 1.0,
        preempt_sharpness: float | None = None,
        max_lag_horizon: int = 4,
        dm=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        total_act = int(total_act)
        if total_act < 1:
            raise ValueError(f"total_act must be >= 1, got {total_act}")
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order!r}")
        if not (0.0 < d_exp <= 1.0):
            raise ValueError(f"d_exp must lie in (0, 1], got {d_exp}")
        if tau_rise_min < 0.0:
            raise ValueError(f"tau_rise_min must be >= 0, got {tau_rise_min}")
        if preempt_sharpness is not None and preempt_sharpness <= 0.0:
            raise ValueError(f"preempt_sharpness must be > 0, got {preempt_sharpness}")
        if max_lag_horizon < 1:
            raise ValueError(f"max_lag_horizon must be >= 1, got {max_lag_horizon}")

        self.total_act = total_act
        self.order = int(order)
        self.per_actuator = bool(per_actuator)
        self.tau_rise_min = float(tau_rise_min)
        self.d_exp = float(d_exp)
        self.preempt_sharpness = None if preempt_sharpness is None else float(preempt_sharpness)
        self.max_lag_horizon = int(max_lag_horizon)
        self._dm_holder = (dm,)

        shape = (total_act,) if self.per_actuator else (1,)
        target_dtype = dtype if dtype is not None else torch.get_default_dtype()

        def _broadcast_param(val, name):
            t = torch.as_tensor(val, device=device, dtype=target_dtype)
            if t.ndim == 0 or t.numel() == 1:
                return t.reshape(1).expand(shape).clone()
            if t.shape == shape:
                return t.clone()
            raise ValueError(f"{name} shape {tuple(t.shape)} incompatible with expected shape {shape}")

        if self.order == 1:
            tr_t = _broadcast_param(tau_rise, "tau_rise")
            if torch.any(tr_t < self.tau_rise_min):
                raise ValueError(f"tau_rise must be >= tau_rise_min ({self.tau_rise_min}).")
            all_zero = bool(torch.all(tr_t == 0.0).item()) and self.tau_rise_min == 0.0
            self.instantaneous = all_zero if instantaneous is None else bool(instantaneous)
            if self.instantaneous:
                self.register_parameter("raw_tau_rise", None)
            else:
                diff = tr_t - self.tau_rise_min
                if torch.any(diff <= 0.0):
                    raise ValueError(
                        "tau_rise must be strictly > tau_rise_min when instantaneous=False."
                    )
                raw_tr = torch.tensor(
                    [_inv_softplus(float(v)) for v in diff.detach().cpu().reshape(-1)],
                    device=device,
                    dtype=target_dtype,
                ).reshape(shape)
                self.raw_tau_rise = nn.Parameter(raw_tr)
            self.register_parameter("raw_omega_0", None)
            self.register_parameter("raw_zeta", None)
        else:
            self.instantaneous = False
            self.register_parameter("raw_tau_rise", None)
            w0_t = _broadcast_param(omega_0, "omega_0")
            z_t = _broadcast_param(zeta, "zeta")
            if torch.any(w0_t <= self._POS_EPS):
                raise ValueError(f"omega_0 must be > {self._POS_EPS}.")
            if torch.any(z_t <= self._POS_EPS):
                raise ValueError(f"zeta must be > {self._POS_EPS}.")
            raw_w0 = torch.tensor(
                [_inv_softplus(float(v) - self._POS_EPS) for v in w0_t.detach().cpu().reshape(-1)],
                device=device,
                dtype=target_dtype,
            ).reshape(shape)
            raw_z = torch.tensor(
                [_inv_softplus(float(v) - self._POS_EPS) for v in z_t.detach().cpu().reshape(-1)],
                device=device,
                dtype=target_dtype,
            ).reshape(shape)
            self.raw_omega_0 = nn.Parameter(raw_w0)
            self.raw_zeta = nn.Parameter(raw_z)

        # Prony viscoelastic creep terms
        if creep_alphas is not None or creep_taus is not None:
            if creep_alphas is None or creep_taus is None:
                raise ValueError("creep_alphas and creep_taus must either both be provided or both be None.")
            ca = torch.as_tensor(creep_alphas, device=device, dtype=target_dtype).reshape(-1)
            ct = torch.as_tensor(creep_taus, device=device, dtype=target_dtype).reshape(-1)
            if ca.shape != ct.shape:
                raise ValueError(
                    f"creep_alphas and creep_taus must have the same length, got {ca.numel()} and {ct.numel()}"
                )
            if n_creep != 0 and n_creep != ca.numel():
                raise ValueError(f"n_creep={n_creep} disagrees with len(creep_alphas)={ca.numel()}")
            n_creep = int(ca.numel())
        else:
            n_creep = int(n_creep)
            if n_creep < 0:
                raise ValueError(f"n_creep must be >= 0, got {n_creep}")
            if n_creep > 0:
                ca = torch.full((n_creep,), 0.05, device=device, dtype=target_dtype)
                ct = torch.tensor(
                    [8.0 * (4.0**p) for p in range(n_creep)], device=device, dtype=target_dtype
                )
            else:
                ca = ct = None

        self.n_creep = n_creep
        if self.n_creep > 0:
            if torch.any(ca <= 0.0):
                raise ValueError("creep_alphas must be strictly positive.")
            if torch.any(ct <= self._POS_EPS):
                raise ValueError(f"creep_taus must be > {self._POS_EPS}.")
            raw_ca = torch.tensor(
                [_inv_softplus(float(v)) for v in ca.detach().cpu().reshape(-1)],
                device=device,
                dtype=target_dtype,
            )
            raw_ct = torch.tensor(
                [_inv_softplus(float(v) - self._POS_EPS) for v in ct.detach().cpu().reshape(-1)],
                device=device,
                dtype=target_dtype,
            )
            self.raw_creep_alphas = nn.Parameter(raw_ca)
            self.raw_creep_taus = nn.Parameter(raw_ct)
        else:
            self.register_parameter("raw_creep_alphas", None)
            self.register_parameter("raw_creep_taus", None)

        # Recurrent streaming state
        self._state: _ZOHState | None = None
        self._u_held: torch.Tensor | None = None
        self._t_frame: int = 0
        self._pending: list[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
        self._dispatch_counter: int = 0
        self._history_snaps: dict[int, tuple[_ZOHState, torch.Tensor]] = {}

    @property
    def dm(self):
        """Optional :class:`AI4AO.DeformableMirror` attached for OPD mapping."""
        return self._dm_holder[0]

    @dm.setter
    def dm(self, value):
        self._dm_holder = (value,)

    def _apply(self, fn):
        super()._apply(fn)
        if self._state is not None:
            self._state = _ZOHState(
                a_fast=fn(self._state.a_fast),
                v_fast=None if self._state.v_fast is None else fn(self._state.v_fast),
                creep=None if self._state.creep is None else fn(self._state.creep),
            )
        if self._u_held is not None:
            self._u_held = fn(self._u_held)
        if self._pending:
            self._pending = [(fn(a), idx, fn(u), fn(g)) for (a, idx, u, g) in self._pending]
        if self._history_snaps:
            self._history_snaps = {
                tf: (
                    _ZOHState(
                        fn(st.a_fast),
                        None if st.v_fast is None else fn(st.v_fast),
                        None if st.creep is None else fn(st.creep),
                    ),
                    fn(uh),
                )
                for tf, (st, uh) in self._history_snaps.items()
            }
        return self

    def _ref_device_dtype(self, fallback_tensor=None):
        for p in self.parameters():
            return p.device, p.dtype
        if fallback_tensor is not None:
            return fallback_tensor.device, fallback_tensor.dtype
        return torch.device("cpu"), torch.get_default_dtype()

    @property
    def tau_rise(self):
        """1st-order rise time in frames (``None`` when ``order == 2``)."""
        if self.order != 1:
            return None
        if self.instantaneous:
            dev, dt = self._ref_device_dtype()
            shape = (self.total_act,) if self.per_actuator else (1,)
            return torch.zeros(shape, device=dev, dtype=dt)
        return self.tau_rise_min + F.softplus(self.raw_tau_rise)

    @property
    def omega_0(self):
        """2nd-order natural frequency in ``rad/frame`` (``None`` when ``order == 1``)."""
        if self.order != 2:
            return None
        return F.softplus(self.raw_omega_0) + self._POS_EPS

    @property
    def zeta(self):
        """2nd-order damping ratio (``None`` when ``order == 1``)."""
        if self.order != 2:
            return None
        return F.softplus(self.raw_zeta) + self._POS_EPS

    @property
    def creep_alphas(self):
        """Prony creep amplitudes ``(P,)`` (``None`` when ``n_creep == 0``)."""
        if self.n_creep == 0:
            return None
        return F.softplus(self.raw_creep_alphas)

    @property
    def creep_taus(self):
        """Prony creep time constants ``(P,)`` in frames (``None`` when ``n_creep == 0``)."""
        if self.n_creep == 0:
            return None
        return F.softplus(self.raw_creep_taus) + self._POS_EPS

    def reset(self):
        """Reset continuous actuator boundary state, held command, and pending arrivals."""
        self._state = None
        self._u_held = None
        self._t_frame = 0
        self._pending = []
        self._dispatch_counter = 0
        self._history_snaps = {}
        return self

    def detach_state(self):
        """Detach recurrent continuous state and pending queue from the autograd graph."""
        if self._state is not None:
            self._state = _ZOHState(
                a_fast=self._state.a_fast.detach(),
                v_fast=None if self._state.v_fast is None else self._state.v_fast.detach(),
                creep=None if self._state.creep is None else self._state.creep.detach(),
            )
        if self._u_held is not None:
            self._u_held = self._u_held.detach()
        if self._pending:
            self._pending = [
                (a.detach(), idx, u.detach(), g.detach()) for (a, idx, u, g) in self._pending
            ]
        if self._history_snaps:
            self._history_snaps = {
                tf: (
                    _ZOHState(
                        st.a_fast.detach(),
                        None if st.v_fast is None else st.v_fast.detach(),
                        None if st.creep is None else st.creep.detach(),
                    ),
                    uh.detach(),
                )
                for tf, (st, uh) in self._history_snaps.items()
            }
        return self

    def _zero_state(self, batch_size: int, device, dtype, n_creep: int) -> _ZOHState:
        a_fast = torch.zeros((batch_size, self.total_act), device=device, dtype=dtype)
        v_fast = (
            torch.zeros((batch_size, self.total_act), device=device, dtype=dtype)
            if self.order == 2
            else None
        )
        creep = (
            torch.zeros((batch_size, n_creep, self.total_act), device=device, dtype=dtype)
            if n_creep > 0
            else None
        )
        return _ZOHState(a_fast=a_fast, v_fast=v_fast, creep=creep)

    def _resolve_dynamics(
        self,
        *,
        device,
        dtype,
        tau_rise=None,
        omega_0=None,
        zeta=None,
        creep_alphas=None,
        creep_taus=None,
    ):
        """Resolve effective fast & creep dynamic parameters onto ``(device, dtype)``."""
        if self.order == 1:
            if tau_rise is not None:
                tr = (
                    tau_rise.to(device=device, dtype=dtype)
                    if torch.is_tensor(tau_rise)
                    else torch.tensor(tau_rise, device=device, dtype=dtype)
                )
                is_inst = (not torch.is_tensor(tau_rise) or not tau_rise.requires_grad) and bool(
                    torch.all(tr == 0.0).item()
                )
            elif self.instantaneous:
                tr = None
                is_inst = True
            else:
                tr = self.tau_rise.to(device=device, dtype=dtype)
                is_inst = False
            w0 = z = None
        else:
            tr = None
            is_inst = False
            w0 = (
                omega_0.to(device=device, dtype=dtype)
                if torch.is_tensor(omega_0)
                else (
                    torch.tensor(omega_0, device=device, dtype=dtype)
                    if omega_0 is not None
                    else self.omega_0.to(device=device, dtype=dtype)
                )
            )
            z = (
                zeta.to(device=device, dtype=dtype)
                if torch.is_tensor(zeta)
                else (
                    torch.tensor(zeta, device=device, dtype=dtype)
                    if zeta is not None
                    else self.zeta.to(device=device, dtype=dtype)
                )
            )

        if (creep_alphas is None) != (creep_taus is None):
            raise ValueError("creep_alphas and creep_taus must either both be provided or both be None.")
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
                raise ValueError(
                    f"creep_alphas and creep_taus must have the same length, got {ca.numel()} and {ct.numel()}"
                )
            if ca.numel() == 0:
                ca = ct = None
        elif self.n_creep > 0:
            ca = self.creep_alphas.to(device=device, dtype=dtype)
            ct = self.creep_taus.to(device=device, dtype=dtype)
        else:
            ca = ct = None

        return is_inst, tr, w0, z, ca, ct

    # --- Exact constant-command sub-segment ODE primitives ---

    def _advance_subseg(
        self,
        state: _ZOHState,
        u_held: torch.Tensor,
        dt: torch.Tensor,
        is_inst: bool,
        tr: torch.Tensor | None,
        w0: torch.Tensor | None,
        z: torch.Tensor | None,
        ct: torch.Tensor | None,
    ) -> _ZOHState:
        """Advance continuous state across constant-command sub-interval of length ``dt`` ``(B, 1)``."""
        if self.order == 1:
            if is_inst:
                # On a zero-duration segment, preserve boundary state; on dt > 0, jumps to u_held
                a_next = torch.where(dt > 0.0, u_held, state.a_fast)
            else:
                decay = torch.exp(-dt / tr)
                a_next = u_held + (state.a_fast - u_held) * decay
            v_next = None
        else:
            sigma = z * w0
            q = (w0 * w0) * (1.0 - z * z)
            ec, ee = _exp_ce_2nd(dt, sigma, q)
            e0 = state.a_fast - u_held
            v0 = state.v_fast
            e_next = e0 * ec + (sigma * e0 + v0) * ee
            v_next = v0 * ec - (sigma * v0 + (w0 * w0) * e0) * ee
            a_next = u_held + e_next

        if ct is not None:
            # state.creep: (B, P, totalAct), u_held: (B, totalAct), dt: (B, 1), ct: (P,)
            u_c = u_held.unsqueeze(1)
            dt_c = dt.unsqueeze(-1)
            ct_c = ct.view(1, -1, 1)
            decay_c = torch.exp(-dt_c / ct_c)
            c_next = u_c + (state.creep - u_c) * decay_c
        else:
            c_next = None

        return _ZOHState(a_fast=a_next, v_fast=v_next, creep=c_next)

    def _readout_instant(
        self,
        state: _ZOHState,
        u_held: torch.Tensor,
        is_inst: bool,
        ca: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute instantaneous effective surface ``a_eff(t) = a_fast(t) + sum_p alpha_p c_p(t)``."""
        a = u_held if (self.order == 1 and is_inst) else state.a_fast
        if ca is not None:
            a = a + (ca.view(1, -1, 1) * state.creep).sum(dim=1)
        return a

    def _subseg_first_moment(
        self,
        state0: _ZOHState,
        state1: _ZOHState,
        u_held: torch.Tensor,
        dt: torch.Tensor,
        is_inst: bool,
        tr: torch.Tensor | None,
        w0: torch.Tensor | None,
        z: torch.Tensor | None,
        ca: torch.Tensor | None,
        ct: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact integral ``int_0^{dt} a_eff(t_a + tau) dtau`` of shape ``(B, totalAct)``."""
        if self.order == 1:
            if is_inst:
                m1 = u_held * dt
            else:
                # u*dt + (a0 - u) * dt * phi1(dt / tr)
                m1 = u_held * dt + (state0.a_fast - u_held) * (dt * _phi1(dt / tr))
        else:
            m1_e = self._subseg_2nd_m1(state0.a_fast - u_held, state0.v_fast, state1.a_fast - u_held, state1.v_fast, dt, w0, z)
            m1 = u_held * dt + m1_e

        if ca is not None:
            u_c = u_held.unsqueeze(1)
            dt_c = dt.unsqueeze(-1)
            ct_c = ct.view(1, -1, 1)
            ca_c = ca.view(1, -1, 1)
            m1_c = u_c * dt_c + (state0.creep - u_c) * (dt_c * _phi1(dt_c / ct_c))
            m1 = m1 + (ca_c * m1_c).sum(dim=1)

        return m1

    @staticmethod
    def _subseg_2nd_m1(e0, v0, e1, v1, dt, w0, z):
        """Exact ``int_0^{dt} e(tau) dtau`` for 2nd-order homogeneous error ``e(tau)``."""
        sigma = z * w0
        w0_sq = w0 * w0
        small = (w0 * dt) < 1e-2

        # Exact ODE identity: w0^2 * int e = 2*sigma*(e0 - e1) + (v0 - v1)
        exact = (2.0 * sigma * (e0 - e1) + (v0 - v1)) / w0_sq

        # 7-term Taylor for tiny w0*dt (< 1e-18 mismatch at boundary, zero float32 cancellation)
        d0 = e0
        d1 = v0
        d2 = -w0_sq * d0 - 2.0 * sigma * d1
        d3 = -w0_sq * d1 - 2.0 * sigma * d2
        d4 = -w0_sq * d2 - 2.0 * sigma * d3
        d5 = -w0_sq * d3 - 2.0 * sigma * d4
        d6 = -w0_sq * d4 - 2.0 * sigma * d5
        taylor = dt * (
            d0
            + dt * (
                0.5 * d1
                + dt * (
                    d2 / 6.0
                    + dt * (d3 / 24.0 + dt * (d4 / 120.0 + dt * (d5 / 720.0 + dt * d6 / 5040.0)))
                )
            )
        )
        return torch.where(small, taylor, exact)

    @staticmethod
    def _subseg_2nd_j2(e0, v0, e1, v1, dt, w0, z):
        """Exact Lyapunov integral ``int_0^{dt} e(tau)^2 dtau`` across all damping regimes."""
        sigma = z * w0
        w0_sq = w0 * w0
        small = (w0 * dt) < 1e-2

        # V(e, v) = ((4*sigma^2 + w0^2)*e^2 + 4*sigma*e*v + v^2) / (4*sigma*w0^2)
        c_ee = 4.0 * sigma * sigma + w0_sq
        denom = 4.0 * sigma * w0_sq
        v_start = (c_ee * e0 * e0 + 4.0 * sigma * e0 * v0 + v0 * v0) / denom
        v_end = (c_ee * e1 * e1 + 4.0 * sigma * e1 * v1 + v1 * v1) / denom
        exact = v_start - v_end

        # Taylor series of e(tau)^2 integrated term-by-term for tiny w0*dt
        d0 = e0
        d1 = v0
        d2 = -w0_sq * d0 - 2.0 * sigma * d1
        d3 = -w0_sq * d1 - 2.0 * sigma * d2
        d4 = -w0_sq * d2 - 2.0 * sigma * d3
        d5 = -w0_sq * d3 - 2.0 * sigma * d4
        d6 = -w0_sq * d4 - 2.0 * sigma * d5
        p = (d0, d1, d2 / 2.0, d3 / 6.0, d4 / 24.0, d5 / 120.0, d6 / 720.0)
        dt_pow = dt
        taylor = torch.zeros_like(e0)
        for m in range(7):
            qm = sum(p[i] * p[m - i] for i in range(m + 1))
            taylor = taylor + (qm / float(m + 1)) * dt_pow
            dt_pow = dt_pow * dt
        return torch.where(small, taylor, exact)

    @staticmethod
    def _subseg_2nd_cross_exp(e0, v0, e1, v1, dt, w0, z, lam):
        """Exact ``int_0^{dt} e(tau) * exp(-lam * tau) dtau`` via ODE integration by parts."""
        sigma = z * w0
        w0_sq = w0 * w0
        # All tensors broadcast against (B, P, totalAct)
        small = ((w0 + lam) * dt) < 1e-2

        denom = w0_sq + 2.0 * sigma * lam + lam * lam
        two_s_plus_l = 2.0 * sigma + lam
        exact = (
            (v0 + two_s_plus_l * e0)
            - (v1 + two_s_plus_l * e1) * torch.exp(-lam * dt)
        ) / denom

        # Taylor series for tiny (w0 + lam)*dt
        d0 = e0
        d1 = v0
        d2 = -w0_sq * d0 - 2.0 * sigma * d1
        d3 = -w0_sq * d1 - 2.0 * sigma * d2
        d4 = -w0_sq * d2 - 2.0 * sigma * d3
        d5 = -w0_sq * d3 - 2.0 * sigma * d4
        d6 = -w0_sq * d4 - 2.0 * sigma * d5
        p = (d0, d1, d2 / 2.0, d3 / 6.0, d4 / 24.0, d5 / 120.0, d6 / 720.0)
        neg_l = -lam
        r = [torch.ones_like(lam)]
        for k in range(1, 7):
            r.append(r[-1] * neg_l / float(k))
        dt_pow = dt
        taylor = torch.zeros_like(exact)
        for m in range(7):
            sm = sum(p[i] * r[m - i] for i in range(m + 1))
            taylor = taylor + (sm / float(m + 1)) * dt_pow
            dt_pow = dt_pow * dt
        return torch.where(small, taylor, exact)

    def _subseg_centered_second_moment(
        self,
        state0: _ZOHState,
        state1: _ZOHState,
        u_held: torch.Tensor,
        dt: torch.Tensor,
        center: torch.Tensor,
        is_inst: bool,
        tr: torch.Tensor | None,
        w0: torch.Tensor | None,
        z: torch.Tensor | None,
        ca: torch.Tensor | None,
        ct: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact centered quadratic integral ``int_0^{dt} (a_eff(t_a + tau) - center)^2 dtau``."""
        w_tot = 1.0 + (ca.sum() if ca is not None else 0.0)
        c0 = w_tot * u_held - center  # (B, totalAct)

        # Collect exponential modes (coeff, rate) for unified cross-term summation
        exp_coeffs: list[torch.Tensor] = []
        exp_rates: list[torch.Tensor] = []

        if self.order == 1:
            if not is_inst:
                exp_coeffs.append(state0.a_fast - u_held)
                exp_rates.append(1.0 / tr)
            acc = (c0 * c0) * dt
        else:
            e0 = state0.a_fast - u_held
            v0 = state0.v_fast
            e1 = state1.a_fast - u_held
            v1 = state1.v_fast
            m1_e = self._subseg_2nd_m1(e0, v0, e1, v1, dt, w0, z)
            j2_e = self._subseg_2nd_j2(e0, v0, e1, v1, dt, w0, z)
            acc = (c0 * c0) * dt + 2.0 * c0 * m1_e + j2_e

        if ca is not None:
            P = ca.shape[0]
            for p_idx in range(P):
                coeff_p = ca[p_idx] * (state0.creep[:, p_idx, :] - u_held)
                rate_p = 1.0 / ct[p_idx]
                exp_coeffs.append(coeff_p)
                exp_rates.append(rate_p)
                if self.order == 2:
                    j_cross = self._subseg_2nd_cross_exp(
                        e0, v0, e1, v1, dt, w0, z, rate_p
                    )
                    acc = acc + 2.0 * coeff_p * j_cross

        n_exp = len(exp_coeffs)
        for i in range(n_exp):
            ci, li = exp_coeffs[i], exp_rates[i]
            # 2 * c0 * ci * int exp(-li * tau)
            acc = acc + 2.0 * c0 * ci * (dt * _phi1(li * dt))
            # ci^2 * int exp(-2 * li * tau)
            acc = acc + (ci * ci) * (dt * _phi1((2.0 * li) * dt))
            for j in range(i + 1, n_exp):
                cj, lj = exp_coeffs[j], exp_rates[j]
                acc = acc + 2.0 * ci * cj * (dt * _phi1((li + lj) * dt))

        return acc

    # --- Event-driven window integration ---

    def _integrate_window(
        self,
        t_init: float,
        state_init: _ZOHState,
        u_held_init: torch.Tensor,
        consumed_init: torch.Tensor,
        w_start: float,
        w_end: float,
        A_sorted: torch.Tensor,
        A_sorted_cpu: torch.Tensor,
        u_sorted: torch.Tensor,
        g_sorted: torch.Tensor,
        *,
        node_fracs: torch.Tensor | None,
        is_inst: bool,
        tr: torch.Tensor | None,
        w0: torch.Tensor | None,
        z: torch.Tensor | None,
        ca: torch.Tensor | None,
        ct: torch.Tensor | None,
    ):
        """Advance from ``t_init`` to ``w_end`` and analytically integrate ``[w_start, w_end]``."""
        B = u_held_init.shape[0]
        device = u_held_init.device
        dtype = u_held_init.dtype
        M = A_sorted.shape[1]
        d_exp = w_end - w_start

        state = state_init
        u_held = u_held_init
        consumed = consumed_init.clone()
        t_cur = torch.full((B, 1), float(t_init), device=device, dtype=dtype)

        # Helper: advance from current t_cur to target_scalar, optionally recording sub-segments
        def _advance_to(target_scalar: float, record: bool):
            nonlocal state, u_held, t_cur
            target = torch.full((B, 1), float(target_scalar), device=device, dtype=dtype)
            segs = []
            # Identify candidate events using CPU copy (zero device syncs per frame)
            if M > 0:
                a_min_col = A_sorted_cpu.min(dim=0).values
                for j in range(M):
                    if float(a_min_col[j]) >= target_scalar:
                        break
                    col_consumed = consumed[:, j]
                    if bool(col_consumed.all()):
                        continue
                    A_j = A_sorted[:, j : j + 1]
                    fire = (~col_consumed) & (A_j.squeeze(-1) < target_scalar)
                    if not bool(fire.any()):
                        continue
                    t_stop = torch.where(fire.unsqueeze(-1), torch.maximum(A_j, t_cur), t_cur)
                    dt = (t_stop - t_cur).clamp_min(0.0)
                    next_state = self._advance_subseg(state, u_held, dt, is_inst, tr, w0, z, ct)
                    if record:
                        segs.append((t_cur, t_stop, state, next_state, u_held, dt))
                    g_j = g_sorted[:, j : j + 1]
                    u_j = u_sorted[:, j, :]
                    u_new = g_j * u_j + (1.0 - g_j) * u_held
                    u_held = torch.where(fire.unsqueeze(-1), u_new, u_held)
                    state = next_state
                    t_cur = t_stop
                    consumed[:, j] = col_consumed | fire

            # Final segment to target
            dt_rem = (target - t_cur).clamp_min(0.0)
            next_state = self._advance_subseg(state, u_held, dt_rem, is_inst, tr, w0, z, ct)
            if record:
                segs.append((t_cur, target, state, next_state, u_held, dt_rem))
            state = next_state
            t_cur = target
            return segs

        # 1. Advance across pre-exposure gap [t_init, w_start] if w_start > t_init
        if w_start > t_init:
            _advance_to(w_start, record=False)

        # 2. If w_start < 0 (e.g. rolling shutter on frame 0), prepend zero-state segment [w_start, min(0, w_end)]
        segments = []
        if w_start < 0.0:
            z_end = min(0.0, w_end)
            zero_dt = torch.full((B, 1), float(z_end - w_start), device=device, dtype=dtype)
            t0_z = torch.full((B, 1), float(w_start), device=device, dtype=dtype)
            t1_z = torch.full((B, 1), float(z_end), device=device, dtype=dtype)
            segments.append((t0_z, t1_z, state, state, u_held, zero_dt))
            t_cur = t1_z

        # 3. Integrate active exposure portion [max(w_start, 0), w_end]
        if w_end > 0.0:
            segments.extend(_advance_to(w_end, record=True))

        # 4. Exact 1st moment -> exposure mean
        m1_total = torch.zeros((B, self.total_act), device=device, dtype=dtype)
        for _, _, st0, st1, uh, dt_s in segments:
            m1_total = m1_total + self._subseg_first_moment(
                st0, st1, uh, dt_s, is_inst, tr, w0, z, ca, ct
            )
        a_mean = m1_total / d_exp

        # 5. Exact centered 2nd moment -> intra-exposure variance
        m2_total = torch.zeros((B, self.total_act), device=device, dtype=dtype)
        for _, _, st0, st1, uh, dt_s in segments:
            m2_total = m2_total + self._subseg_centered_second_moment(
                st0, st1, uh, dt_s, a_mean, is_inst, tr, w0, z, ca, ct
            )
        a_var = (m2_total / d_exp).clamp_min(0.0)

        # 6. Optional exact instantaneous sub-exposure quadrature nodes
        a_nodes = None
        if node_fracs is not None:
            Q = node_fracs.shape[0]
            node_list = []
            for q_idx in range(Q):
                t_q = w_start + float(node_fracs[q_idx].item()) * d_exp
                assigned = torch.zeros((B,), device=device, dtype=torch.bool)
                node_val = torch.zeros((B, self.total_act), device=device, dtype=dtype)
                for s_idx, (ts0, ts1, st0, _, uh, _) in enumerate(segments):
                    is_last = s_idx == len(segments) - 1
                    lo = ts0.squeeze(-1)
                    hi = ts1.squeeze(-1)
                    in_seg = (~assigned) & (t_q >= lo) & ((t_q <= hi) if is_last else (t_q < hi))
                    if bool(in_seg.any()):
                        delta_q = (t_q - ts0).clamp_min(0.0)
                        st_q = self._advance_subseg(st0, uh, delta_q, is_inst, tr, w0, z, ct)
                        val_q = self._readout_instant(st_q, uh, is_inst, ca)
                        node_val = torch.where(in_seg.unsqueeze(-1), val_q, node_val)
                        assigned = assigned | in_seg
                node_list.append(node_val)
            a_nodes = torch.stack(node_list, dim=1)  # (B, Q, totalAct)

        return ZOHExposureOutput(a_mean, a_var, a_nodes), state, u_held, consumed

    def _prepare_node_fracs(self, n_nodes, node_fracs, *, device, dtype):
        if node_fracs is not None:
            nf = (
                node_fracs.to(device=device, dtype=dtype).reshape(-1)
                if torch.is_tensor(node_fracs)
                else torch.tensor(node_fracs, device=device, dtype=dtype).reshape(-1)
            )
            if nf.numel() < 1:
                raise ValueError("node_fracs must be non-empty.")
            return nf
        if n_nodes is not None:
            if isinstance(n_nodes, bool) or int(n_nodes) != n_nodes or n_nodes < 1:
                raise ValueError(f"n_nodes must be an integer >= 1, got {n_nodes!r}")
            return _gl_unit_nodes(int(n_nodes), device=device, dtype=dtype)
        return None

    def _normalize_batch_events(self, u_seq, arrivals, preemption, delay, t_start: int):
        B, T, _ = u_seq.shape
        device, dtype = u_seq.device, u_seq.dtype

        if arrivals is None:
            t_idx = torch.arange(t_start, t_start + T, device=device, dtype=dtype).unsqueeze(0)
            if delay is None:
                A = t_idx.expand(B, T)
            else:
                d_t = (
                    delay.to(device=device, dtype=dtype)
                    if torch.is_tensor(delay)
                    else torch.tensor(delay, device=device, dtype=dtype)
                )
                if d_t.ndim == 0:
                    A = t_idx + d_t
                    A = A.expand(B, T)
                elif d_t.ndim == 1:
                    if d_t.shape[0] == T:
                        A = t_idx + d_t.unsqueeze(0)
                        A = A.expand(B, T)
                    elif d_t.shape[0] == B:
                        A = t_idx + d_t.unsqueeze(1)
                    elif d_t.shape[0] == 1:
                        A = (t_idx + d_t.reshape(1, 1)).expand(B, T)
                    else:
                        raise ValueError(f"1-D delay length {d_t.shape[0]} matches neither T={T} nor B={B}.")
                elif d_t.ndim == 2:
                    A = t_idx + torch.broadcast_to(d_t, (B, T))
                else:
                    raise ValueError(f"delay must be 0-D, 1-D, or 2-D, got {d_t.ndim}-D.")
        else:
            A_t = (
                arrivals.to(device=device, dtype=dtype)
                if torch.is_tensor(arrivals)
                else torch.tensor(arrivals, device=device, dtype=dtype)
            )
            if A_t.ndim == 1 and A_t.shape[0] == T:
                A = A_t.unsqueeze(0).expand(B, T)
            elif A_t.ndim == 2:
                A = torch.broadcast_to(A_t, (B, T))
            else:
                raise ValueError(f"arrivals must have shape (T,) or (B, T), got {tuple(A_t.shape)}")

        if preemption is None:
            g = torch.ones((B, T), device=device, dtype=dtype)
        else:
            g_t = (
                preemption.to(device=device, dtype=dtype)
                if torch.is_tensor(preemption)
                else torch.tensor(preemption, device=device, dtype=dtype)
            )
            if g_t.ndim == 0:
                g = g_t.expand(B, T)
            elif g_t.ndim == 1 and g_t.shape[0] == T:
                g = g_t.unsqueeze(0).expand(B, T)
            elif g_t.ndim == 2:
                g = torch.broadcast_to(g_t, (B, T))
            else:
                raise ValueError(
                    f"preemption must have shape (T,) or (B, T), got {tuple(g_t.shape)}"
                )

        return A, g

    def unroll(
        self,
        u_seq: torch.Tensor,
        arrivals=None,
        *,
        preemption=None,
        preempt_sharpness: float | None = None,
        delay=None,
        d_exp: float | None = None,
        n_nodes: int | None = None,
        node_fracs=None,
        lag_offsets=None,
        tau_rise=None,
        omega_0=None,
        zeta=None,
        creep_alphas=None,
        creep_taus=None,
        reset_state: bool = True,
    ) -> ZOHExposureOutput:
        """Unroll continuous-time ZOH actuator dynamics over a command sequence ``(B, T, totalAct)``.

        Parameters
        ----------
        u_seq : torch.Tensor
            Actuator command sequence of shape ``(B, T, totalAct)``.
        arrivals : torch.Tensor, optional
            Arrival timestamps ``A_n`` in frames of shape ``(T,)`` or ``(B, T)``.
            When omitted, derived as ``t_n + delay`` (default ``delay = 0.0``).
        preemption : torch.Tensor, optional
            CACAO preemption weights ``g_n`` in ``(0, 1]`` of shape ``(T,)`` or ``(B, T)``.
        preempt_sharpness : float, optional
            Optional CACAO preemption sigmoid sharpness :math:`\\eta > 0` applied when
            ``preemption is None`` (defaults to ``self.preempt_sharpness``). Updates
            both existing in-flight pending commands and newly dispatched commands
            causally so streaming :meth:`step` and chunked ``unroll`` match full ``unroll``.
        delay : float or torch.Tensor, optional
            Relative command delay(s) in frames used when ``arrivals is None``.
        d_exp : float, optional
            Exposure fraction in ``(0, 1]`` frames (defaults to ``self.d_exp``).
        n_nodes : int, optional
            Number of Gauss-Legendre sub-exposure quadrature nodes ``Q`` to emit in ``a_nodes``.
        node_fracs : sequence or torch.Tensor, optional
            Explicit fractional node offsets in ``[0, 1]`` within each exposure window.
        lag_offsets : sequence or torch.Tensor, optional
            Optional non-negative row-skew lag offsets ``(G,)`` in frames; adds a
            ``G`` axis after ``T`` in outputs.
        tau_rise, omega_0, zeta, creep_alphas, creep_taus : optional
            Optional differentiable dynamic overrides (e.g. from :class:`DMEpochSchedule`).
        reset_state : bool, optional
            If ``True`` (default), reset recurrent state before unrolling; set
            ``False`` to continue seamlessly across chunks.

        Returns
        -------
        ZOHExposureOutput
            ``(a_exp_mean, a_exp_var, a_nodes)`` over all ``T`` frames.
        """
        if not torch.is_tensor(u_seq) or u_seq.ndim != 3 or u_seq.shape[-1] != self.total_act:
            raise ValueError(
                f"u_seq must have shape (B, T, {self.total_act}), "
                f"got {tuple(u_seq.shape) if torch.is_tensor(u_seq) else type(u_seq).__name__}"
            )
        if reset_state:
            self.reset()

        B, T, _ = u_seq.shape
        device, dtype = u_seq.device, u_seq.dtype
        eff_d_exp = self.d_exp if d_exp is None else float(d_exp)
        if not (0.0 < eff_d_exp <= 1.0):
            raise ValueError(f"d_exp must lie in (0, 1], got {eff_d_exp}")
        eff_sharp = self.preempt_sharpness if preempt_sharpness is None else float(preempt_sharpness)
        if eff_sharp is not None and eff_sharp <= 0.0:
            raise ValueError(f"preempt_sharpness must be > 0, got {eff_sharp}")

        is_inst, tr, w0, z, ca, ct = self._resolve_dynamics(
            device=device,
            dtype=dtype,
            tau_rise=tau_rise,
            omega_0=omega_0,
            zeta=zeta,
            creep_alphas=creep_alphas,
            creep_taus=creep_taus,
        )
        eff_n_creep = 0 if ca is None else int(ca.shape[0])
        nf = self._prepare_node_fracs(n_nodes, node_fracs, device=device, dtype=dtype)

        t_start = self._t_frame
        A_new, g_new = self._normalize_batch_events(u_seq, arrivals, preemption, delay, t_start)

        # Assign strictly increasing dispatch indices to newly arrived events
        new_dispatch_ids = [self._dispatch_counter + i for i in range(T)]
        self._dispatch_counter += T

        # Live causal CACAO preemption when preemption is not explicitly supplied
        if preemption is None and eff_sharp is not None:
            # 1. Preempt older in-flight pending events m < n against all new arrivals n
            if self._pending:
                updated_pending = []
                for A_m, idx_m, u_m, g_m in self._pending:
                    # diff: (B, T) = A_new - A_m
                    log_factor = F.logsigmoid(eff_sharp * (A_new - A_m.unsqueeze(1))).sum(dim=1)
                    updated_pending.append((A_m, idx_m, u_m, g_m * torch.exp(log_factor)))
                self._pending = updated_pending

            # 2. Preempt within the new batch (m < n)
            if T > 1:
                log_g_new = torch.zeros_like(A_new)
                for delta in range(1, T):
                    diff = A_new[:, delta:] - A_new[:, :-delta]
                    log_g_new = log_g_new + F.pad(F.logsigmoid(eff_sharp * diff), (0, delta), value=0.0)
                g_new = torch.exp(log_g_new)

        # Merge retained recent/in-flight events from earlier steps/chunks (preserve dispatch order for stable tie-breaks)
        if self._pending:
            p_A = torch.stack([item[0] for item in self._pending], dim=1)
            p_ids = [item[1] for item in self._pending]
            p_u = torch.stack([item[2] for item in self._pending], dim=1)
            p_g = torch.stack([item[3] for item in self._pending], dim=1)
            A_all = torch.cat((p_A, A_new), dim=1)
            all_ids = p_ids + new_dispatch_ids
            u_all = torch.cat((p_u, u_seq), dim=1)
            g_all = torch.cat((p_g, g_new), dim=1)
        else:
            A_all, all_ids, u_all, g_all = A_new, new_dispatch_ids, u_seq, g_new

        # Sort chronologically by ascending arrival time (stable tie-break by dispatch order)
        # First order by dispatch id so torch.argsort(..., stable=True) breaks ties strictly by dispatch id
        if len(all_ids) > 1 and any(all_ids[i] > all_ids[i + 1] for i in range(len(all_ids) - 1)):
            disp_perm = sorted(range(len(all_ids)), key=lambda i: all_ids[i])
            perm_t = torch.tensor(disp_perm, device=device, dtype=torch.long)
            A_all = A_all.index_select(1, perm_t)
            u_all = u_all.index_select(1, perm_t)
            g_all = g_all.index_select(1, perm_t)
            all_ids = [all_ids[i] for i in disp_perm]

        sort_idx = torch.argsort(A_all, dim=1, stable=True)
        A_sorted = torch.gather(A_all, 1, sort_idx)
        g_sorted = torch.gather(g_all, 1, sort_idx)
        u_sorted = torch.gather(u_all, 1, sort_idx.unsqueeze(-1).expand(-1, -1, self.total_act))
        A_sorted_cpu = A_sorted.detach().cpu()

        if self._state is None:
            state = self._zero_state(B, device, dtype, eff_n_creep)
            u_held = torch.zeros((B, self.total_act), device=device, dtype=dtype)
        else:
            state = self._state
            u_held = self._u_held

        # Persist integer-boundary snapshots across steps/chunks for lag_offsets > 0
        if t_start not in self._history_snaps:
            self._history_snaps[t_start] = (state, u_held)

        # Optional lag_offsets (G,) for rolling-shutter queries
        lags_list = None
        max_lag_val = 0.0
        if lag_offsets is not None:
            lo_t = (
                lag_offsets.detach().cpu().reshape(-1)
                if torch.is_tensor(lag_offsets)
                else torch.tensor(lag_offsets, dtype=torch.float64).reshape(-1)
            )
            if torch.any(lo_t < 0.0):
                raise ValueError("lag_offsets must be non-negative.")
            lags_list = [float(v) for v in lo_t]
            max_lag_val = max(lags_list) if lags_list else 0.0

        # Invariant: at integer boundary t_init, events with A < t_init are already reflected
        # in (state_at_t_init, u_held_at_t_init) and events with A >= t_init are not yet applied.
        consumed = A_sorted < float(t_start)

        means, vars_, nodes_list = [], [], []
        for step_idx in range(T):
            t_k = t_start + step_idx
            t_end = t_k + 1

            # Primary frame advance [t_k, t_k + 1] (window [t_k + 1 - d_exp, t_k + 1])
            out_main, next_state, next_u_held, next_consumed = self._integrate_window(
                t_init=float(t_k),
                state_init=state,
                u_held_init=u_held,
                consumed_init=consumed,
                w_start=float(t_end) - eff_d_exp,
                w_end=float(t_end),
                A_sorted=A_sorted,
                A_sorted_cpu=A_sorted_cpu,
                u_sorted=u_sorted,
                g_sorted=g_sorted,
                node_fracs=nf,
                is_inst=is_inst,
                tr=tr,
                w0=w0,
                z=z,
                ca=ca,
                ct=ct,
            )

            if lags_list is None:
                means.append(out_main.a_exp_mean)
                vars_.append(out_main.a_exp_var)
                if nf is not None:
                    nodes_list.append(out_main.a_nodes)
            else:
                g_means, g_vars, g_nodes = [], [], []
                for lag_val in lags_list:
                    if lag_val == 0.0:
                        g_means.append(out_main.a_exp_mean)
                        g_vars.append(out_main.a_exp_var)
                        if nf is not None:
                            g_nodes.append(out_main.a_nodes)
                    else:
                        w_e = float(t_end) - lag_val
                        w_s = w_e - eff_d_exp
                        if w_s < 0.0:
                            base_t = 0
                            base_st = self._zero_state(B, device, dtype, eff_n_creep)
                            base_uh = torch.zeros((B, self.total_act), device=device, dtype=dtype)
                        else:
                            base_t = min(math.floor(w_s), t_k)
                            if base_t not in self._history_snaps:
                                raise RuntimeError(
                                    f"Requested lag_offset={lag_val} requires boundary snapshot at "
                                    f"frame {base_t}, outside retained horizon {sorted(self._history_snaps.keys())}. "
                                    f"Increase max_lag_horizon on MarkovZOHActuatorEngine."
                                )
                            base_st, base_uh = self._history_snaps[base_t]
                        base_cons = A_sorted < float(base_t)
                        out_g, _, _, _ = self._integrate_window(
                            t_init=float(base_t),
                            state_init=base_st,
                            u_held_init=base_uh,
                            consumed_init=base_cons,
                            w_start=w_s,
                            w_end=w_e,
                            A_sorted=A_sorted,
                            A_sorted_cpu=A_sorted_cpu,
                            u_sorted=u_sorted,
                            g_sorted=g_sorted,
                            node_fracs=nf,
                            is_inst=is_inst,
                            tr=tr,
                            w0=w0,
                            z=z,
                            ca=ca,
                            ct=ct,
                        )
                        g_means.append(out_g.a_exp_mean)
                        g_vars.append(out_g.a_exp_var)
                        if nf is not None:
                            g_nodes.append(out_g.a_nodes)
                means.append(torch.stack(g_means, dim=1))
                vars_.append(torch.stack(g_vars, dim=1))
                if nf is not None:
                    nodes_list.append(torch.stack(g_nodes, dim=1))

            state, u_held, consumed = next_state, next_u_held, next_consumed
            self._history_snaps[t_end] = (state, u_held)

        # Persist boundary state, rolling boundary snapshots, and events within the retained horizon
        t_final = t_start + T
        self._state = state
        self._u_held = u_held
        self._t_frame = t_final

        eff_horizon = max(self.max_lag_horizon, int(math.ceil(max_lag_val + eff_d_exp)) + 1)
        keep_from = max(0, t_final - eff_horizon)
        self._history_snaps = {k: v for k, v in self._history_snaps.items() if k >= keep_from}

        # Retain events that may still arrive in future frames OR fall inside retained lag-offset windows
        A_all_cpu = A_all.detach().cpu()
        self._pending = []
        for j in range(A_all.shape[1]):
            if float(A_all_cpu[:, j].max().item()) >= float(keep_from):
                self._pending.append((A_all[:, j], all_ids[j], u_all[:, j, :], g_all[:, j]))

        a_mean_seq = torch.stack(means, dim=1)
        a_var_seq = torch.stack(vars_, dim=1)
        a_nodes_seq = torch.stack(nodes_list, dim=1) if nf is not None else None
        return ZOHExposureOutput(a_mean_seq, a_var_seq, a_nodes_seq)

    def step(
        self,
        u: torch.Tensor,
        arrival=None,
        *,
        preemption=None,
        preempt_sharpness: float | None = None,
        delay=None,
        d_exp: float | None = None,
        n_nodes: int | None = None,
        node_fracs=None,
        lag_offsets=None,
        tau_rise=None,
        omega_0=None,
        zeta=None,
        creep_alphas=None,
        creep_taus=None,
    ) -> ZOHExposureOutput:
        """Advance the ZOH engine by a single frame ``t -> t + 1`` for command ``u`` ``(B, totalAct)``."""
        if not torch.is_tensor(u) or u.ndim != 2 or u.shape[-1] != self.total_act:
            raise ValueError(
                f"u must have shape (B, {self.total_act}), "
                f"got {tuple(u.shape) if torch.is_tensor(u) else type(u).__name__}"
            )
        B = u.shape[0]
        arr_seq = None
        if arrival is not None:
            a_t = (
                arrival.to(device=u.device, dtype=u.dtype)
                if torch.is_tensor(arrival)
                else torch.tensor(arrival, device=u.device, dtype=u.dtype)
            )
            arr_seq = torch.broadcast_to(a_t.reshape(-1, 1) if a_t.ndim >= 1 else a_t.reshape(1, 1), (B, 1))
        pre_seq = None
        if preemption is not None:
            p_t = (
                preemption.to(device=u.device, dtype=u.dtype)
                if torch.is_tensor(preemption)
                else torch.tensor(preemption, device=u.device, dtype=u.dtype)
            )
            pre_seq = torch.broadcast_to(p_t.reshape(-1, 1) if p_t.ndim >= 1 else p_t.reshape(1, 1), (B, 1))

        out = self.unroll(
            u.unsqueeze(1),
            arrivals=arr_seq,
            preemption=pre_seq,
            preempt_sharpness=preempt_sharpness,
            delay=delay,
            d_exp=d_exp,
            n_nodes=n_nodes,
            node_fracs=node_fracs,
            lag_offsets=lag_offsets,
            tau_rise=tau_rise,
            omega_0=omega_0,
            zeta=zeta,
            creep_alphas=creep_alphas,
            creep_taus=creep_taus,
            reset_state=False,
        )
        return ZOHExposureOutput(
            out.a_exp_mean.squeeze(1),
            out.a_exp_var.squeeze(1),
            None if out.a_nodes is None else out.a_nodes.squeeze(1),
        )

    def subexposure_bin_means(
        self,
        u_seq: torch.Tensor,
        arrivals=None,
        *,
        bin_edges,
        preemption=None,
        preempt_sharpness: float | None = None,
        delay=None,
        tau_rise=None,
        omega_0=None,
        zeta=None,
        creep_alphas=None,
        creep_taus=None,
        reset_state: bool = True,
    ) -> torch.Tensor:
        """Analytically average actuator states over ``Q`` contiguous sub-exposure bins per frame.

        Given relative bin edges ``bin_edges`` ``(Q + 1,)`` with
        :math:`e_0 < e_1 < \\dots < e_Q = 0` (in frames relative to frame end
        :math:`t_k = k`), computes for each frame ``t`` and bin ``q`` the exact
        analytical bin average

        .. math::

            \\bar{a}_{t, q} = \\frac{1}{e_{q+1} - e_q}
            \\int_{t_k + e_q}^{t_k + e_{q+1}} a_{\\text{eff}}(\\xi)\\,d\\xi

        returning shape ``(B, T, Q, totalAct)`` (for 3-D ``u_seq`` ``(B, T, totalAct)``)
        or ``(B, Q, totalAct)`` (for 2-D ``u_seq`` ``(B, totalAct)``). Pair with
        :meth:`AI4AO.TorchPropagator.WFS.forward_subexposures` for smooth
        differentiable sCMOS rolling-shutter and sub-exposure integration.
        """
        is_single = u_seq.ndim == 2
        if is_single:
            u_in = u_seq.unsqueeze(1)
            arr_in = None if arrivals is None else (
                arrivals.reshape(-1, 1) if torch.is_tensor(arrivals) and arrivals.ndim >= 1
                else (arrivals.reshape(1, 1) if torch.is_tensor(arrivals) else arrivals)
            )
            pre_in = None if preemption is None else (
                preemption.reshape(-1, 1) if torch.is_tensor(preemption) and preemption.ndim >= 1
                else (preemption.reshape(1, 1) if torch.is_tensor(preemption) else preemption)
            )
        else:
            u_in, arr_in, pre_in = u_seq, arrivals, preemption

        edges_t = (
            bin_edges.detach().cpu().reshape(-1)
            if torch.is_tensor(bin_edges)
            else torch.tensor(bin_edges, dtype=torch.float64).reshape(-1)
        )
        if edges_t.numel() < 2 or torch.any(edges_t[1:] <= edges_t[:-1]):
            raise ValueError("bin_edges must be a strictly increasing sequence of length Q + 1 >= 2.")
        edges = [float(v) for v in edges_t]
        Q = len(edges) - 1

        if reset_state and not is_single:
            self.reset()

        B, T, _ = u_in.shape
        device, dtype = u_in.device, u_in.dtype
        eff_sharp = self.preempt_sharpness if preempt_sharpness is None else float(preempt_sharpness)
        is_inst, tr, w0, z, ca, ct = self._resolve_dynamics(
            device=device,
            dtype=dtype,
            tau_rise=tau_rise,
            omega_0=omega_0,
            zeta=zeta,
            creep_alphas=creep_alphas,
            creep_taus=creep_taus,
        )
        eff_n_creep = 0 if ca is None else int(ca.shape[0])

        t_start = self._t_frame
        A_new, g_new = self._normalize_batch_events(u_in, arr_in, pre_in, delay, t_start)
        new_dispatch_ids = [self._dispatch_counter + i for i in range(T)]
        self._dispatch_counter += T

        if pre_in is None and eff_sharp is not None:
            if self._pending:
                self._pending = [
                    (
                        A_m,
                        idx_m,
                        u_m,
                        g_m * torch.exp(F.logsigmoid(eff_sharp * (A_new - A_m.unsqueeze(1))).sum(dim=1)),
                    )
                    for (A_m, idx_m, u_m, g_m) in self._pending
                ]
            if T > 1:
                log_g_new = torch.zeros_like(A_new)
                for delta in range(1, T):
                    diff = A_new[:, delta:] - A_new[:, :-delta]
                    log_g_new = log_g_new + F.pad(F.logsigmoid(eff_sharp * diff), (0, delta), value=0.0)
                g_new = torch.exp(log_g_new)

        if self._pending:
            p_A = torch.stack([item[0] for item in self._pending], dim=1)
            p_ids = [item[1] for item in self._pending]
            p_u = torch.stack([item[2] for item in self._pending], dim=1)
            p_g = torch.stack([item[3] for item in self._pending], dim=1)
            A_all = torch.cat((p_A, A_new), dim=1)
            all_ids = p_ids + new_dispatch_ids
            u_all = torch.cat((p_u, u_in), dim=1)
            g_all = torch.cat((p_g, g_new), dim=1)
        else:
            A_all, all_ids, u_all, g_all = A_new, new_dispatch_ids, u_in, g_new

        if len(all_ids) > 1 and any(all_ids[i] > all_ids[i + 1] for i in range(len(all_ids) - 1)):
            disp_perm = sorted(range(len(all_ids)), key=lambda i: all_ids[i])
            perm_t = torch.tensor(disp_perm, device=device, dtype=torch.long)
            A_all = A_all.index_select(1, perm_t)
            u_all = u_all.index_select(1, perm_t)
            g_all = g_all.index_select(1, perm_t)
            all_ids = [all_ids[i] for i in disp_perm]

        sort_idx = torch.argsort(A_all, dim=1, stable=True)
        A_sorted = torch.gather(A_all, 1, sort_idx)
        g_sorted = torch.gather(g_all, 1, sort_idx)
        u_sorted = torch.gather(u_all, 1, sort_idx.unsqueeze(-1).expand(-1, -1, self.total_act))
        A_sorted_cpu = A_sorted.detach().cpu()

        if self._state is None:
            state = self._zero_state(B, device, dtype, eff_n_creep)
            u_held = torch.zeros((B, self.total_act), device=device, dtype=dtype)
        else:
            state = self._state
            u_held = self._u_held

        if t_start not in self._history_snaps:
            self._history_snaps[t_start] = (state, u_held)

        max_span = max(abs(edges[0]), 1.0)
        consumed = A_sorted < float(t_start)
        frame_bins = []

        for step_idx in range(T):
            t_k = t_start + step_idx
            t_end = t_k + 1

            # Advance canonical integer boundary state [t_k, t_k + 1]
            _, next_state, next_u_held, next_consumed = self._integrate_window(
                t_init=float(t_k),
                state_init=state,
                u_held_init=u_held,
                consumed_init=consumed,
                w_start=float(t_k),
                w_end=float(t_end),
                A_sorted=A_sorted,
                A_sorted_cpu=A_sorted_cpu,
                u_sorted=u_sorted,
                g_sorted=g_sorted,
                node_fracs=None,
                is_inst=is_inst,
                tr=tr,
                w0=w0,
                z=z,
                ca=ca,
                ct=ct,
            )

            # Integrate each contiguous sub-exposure bin [t_end + e_q, t_end + e_{q+1}]
            q_means = []
            w_first = float(t_end) + edges[0]
            if w_first < 0.0:
                cur_t = 0.0
                cur_st = self._zero_state(B, device, dtype, eff_n_creep)
                cur_uh = torch.zeros((B, self.total_act), device=device, dtype=dtype)
                cur_cons = A_sorted < 0.0
            else:
                base_t = min(math.floor(w_first), t_k)
                cur_st, cur_uh = self._history_snaps[base_t]
                cur_t = float(base_t)
                cur_cons = A_sorted < cur_t

            for q_idx in range(Q):
                b_start = float(t_end) + edges[q_idx]
                b_end = float(t_end) + edges[q_idx + 1]
                out_q, cur_st, cur_uh, cur_cons = self._integrate_window(
                    t_init=cur_t,
                    state_init=cur_st,
                    u_held_init=cur_uh,
                    consumed_init=cur_cons,
                    w_start=b_start,
                    w_end=b_end,
                    A_sorted=A_sorted,
                    A_sorted_cpu=A_sorted_cpu,
                    u_sorted=u_sorted,
                    g_sorted=g_sorted,
                    node_fracs=None,
                    is_inst=is_inst,
                    tr=tr,
                    w0=w0,
                    z=z,
                    ca=ca,
                    ct=ct,
                )
                cur_t = max(cur_t, b_end)
                q_means.append(out_q.a_exp_mean)

            frame_bins.append(torch.stack(q_means, dim=1))  # (B, Q, totalAct)
            state, u_held, consumed = next_state, next_u_held, next_consumed
            self._history_snaps[t_end] = (state, u_held)

        t_final = t_start + T
        self._state = state
        self._u_held = u_held
        self._t_frame = t_final

        eff_horizon = max(self.max_lag_horizon, int(math.ceil(max_span)) + 1)
        keep_from = max(0, t_final - eff_horizon)
        self._history_snaps = {k: v for k, v in self._history_snaps.items() if k >= keep_from}
        A_all_cpu = A_all.detach().cpu()
        self._pending = [
            (A_all[:, j], all_ids[j], u_all[:, j, :], g_all[:, j])
            for j in range(A_all.shape[1])
            if float(A_all_cpu[:, j].max().item()) >= float(keep_from)
        ]

        out_bins = torch.stack(frame_bins, dim=1)  # (B, T, Q, totalAct)
        return out_bins.squeeze(1) if is_single else out_bins

    def opd_from_exposure(self, exposure: ZOHExposureOutput, dm=None):
        """Map exposure-averaged actuator states to OPD surfaces ``(..., Nres, Nres)`` in meters."""
        target_dm = self.dm if dm is None else dm
        if target_dm is None:
            raise ValueError("opd_from_exposure requires a DeformableMirror via dm= or construction.")
        a_mean = exposure.a_exp_mean
        lead = a_mean.shape[:-1]
        opd = target_dm(a_mean.reshape(-1, self.total_act))
        return opd.reshape(*lead, *opd.shape[1:])

    def surface_step(self, u: torch.Tensor, arrival=None, *, dm=None, return_exposure: bool = False, **kwargs):
        """Step by one frame and map ``a_exp_mean`` through ``dm`` to OPD ``(B, Nres, Nres)`` in meters."""
        out = self.step(u, arrival=arrival, **kwargs)
        opd = self.opd_from_exposure(out, dm=dm)
        return (opd, out) if return_exposure else opd

    def forward(self, u: torch.Tensor, arrivals=None, **kwargs) -> ZOHExposureOutput:
        """Unroll 3-D ``(B, T, totalAct)`` or step 2-D ``(B, totalAct)`` commands."""
        if u.ndim == 3:
            return self.unroll(u, arrivals=arrivals, **kwargs)
        return self.step(u, arrival=arrivals, **kwargs)


# ---------------------------------------------------------------------------
# Causal CACAO latest-frame-wins RTC latency & tridiagonal Markov Gaussian KL
# ---------------------------------------------------------------------------


class DropStaleRTCDelay(nn.Module):
    """Reparameterized stationary AR(1) RTC latency with hard dead-time floor and CACAO preemption.

    Models stochastic processing latency :math:`d_t \\ge \\tau_{\\min} > 0` (frames)
    via a stationary Gaussian AR(1) latent trajectory:

    .. math::

        z_0 &= \\mu_z + \\frac{\\sigma_z}{\\sqrt{1 - \\alpha^2}}\\,\\epsilon_0, \\\\
        z_t &= (1 - \\alpha)\\mu_z + \\alpha z_{t-1} + \\sigma_z \\epsilon_t \\quad (t \\ge 1),

    mapped above the hardware transport/readout dead-time floor
    :math:`\\tau_{\\min} > 0`:

    .. math::

        d_t = \\tau_{\\min} + (\\tau_{\\max} - \\tau_{\\min})\\operatorname{sigmoid}(z_t) + j_t^{\\text{stall}},
        \\qquad A_t = t + d_t.

    Implements CACAO shared-memory latest-frame-wins preemption via smooth
    superseding weights

    .. math::

        g_m = \\prod_{n = m + 1}^{\\min(m + W, T - 1)} \\operatorname{sigmoid}\\!\\big(\\eta\\,(A_n - A_m)\\big),

    and evaluates the exact :math:`O(T)` tridiagonal Markov Gaussian variational
    KL divergence :math:`\\operatorname{KL}(q_{\\text{Markov}} \\,\\|\\, p_{\\text{AR(1)}})`
    without interior posterior variance collapse.

    Parameters
    ----------
    tau_min : float, optional
        Hard hardware dead-time floor in frames (must be ``> 0``, default ``0.5``).
    tau_max : float, optional
        Nominal upper latency bound in frames (must be ``> tau_min``, default ``4.0``).
    mu_z : float, optional
        Initial latent AR(1) stationary mean (default ``0.0``).
    alpha : float, optional
        Initial AR(1) lag-1 persistence in ``(0, 1)`` (default ``0.8``).
    sigma_z : float, optional
        Initial AR(1) innovation standard deviation ``> 1e-6`` (default ``0.3``).
    preempt_sharpness : float, optional
        Sigmoid sharpness :math:`\\eta > 0` for CACAO preemption gating (default ``30.0``).
    preempt_window : int, optional
        Lookahead horizon ``W`` in frames for preemption checks. Defaults to
        ``max(ceil(tau_max - tau_min) + 8, 12)``.
    stall_prob : float, optional
        Per-frame probability of injecting a positive OS/DMA stall spike (default ``0.0``).
    stall_scale : float, optional
        Exponential mean duration (in frames) of injected stall spikes (default ``0.0``).
    device : str or torch.device, optional
        Device for learnable parameters.
    dtype : torch.dtype, optional
        Floating-point dtype for learnable parameters.
    """

    _SIGMA_EPS = 1e-6

    def __init__(
        self,
        tau_min: float = 0.5,
        tau_max: float = 4.0,
        mu_z: float = 0.0,
        alpha: float = 0.8,
        sigma_z: float = 0.3,
        *,
        preempt_sharpness: float = 30.0,
        preempt_window: int | None = None,
        stall_prob: float = 0.0,
        stall_scale: float = 0.0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if tau_min <= 0.0:
            raise ValueError(f"tau_min must be strictly > 0, got {tau_min}")
        if tau_max <= tau_min:
            raise ValueError(f"tau_max ({tau_max}) must be strictly > tau_min ({tau_min})")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
        if sigma_z <= self._SIGMA_EPS:
            raise ValueError(f"sigma_z must be > {self._SIGMA_EPS}, got {sigma_z}")
        if preempt_sharpness <= 0.0:
            raise ValueError(f"preempt_sharpness must be > 0, got {preempt_sharpness}")
        if not (0.0 <= stall_prob <= 1.0):
            raise ValueError(f"stall_prob must lie in [0, 1], got {stall_prob}")
        if stall_scale < 0.0:
            raise ValueError(f"stall_scale must be >= 0, got {stall_scale}")

        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.preempt_sharpness = float(preempt_sharpness)
        self.preempt_window = (
            max(int(math.ceil(self.tau_max - self.tau_min)) + 8, 12)
            if preempt_window is None
            else int(preempt_window)
        )
        if self.preempt_window < 1:
            raise ValueError(f"preempt_window must be >= 1, got {self.preempt_window}")
        self.stall_prob = float(stall_prob)
        self.stall_scale = float(stall_scale)

        raw_alpha_val = math.log(alpha / (1.0 - alpha))
        raw_sigma_val = _inv_softplus(sigma_z - self._SIGMA_EPS)

        self.mu_z = nn.Parameter(torch.tensor(float(mu_z), device=device, dtype=dtype))
        self.raw_alpha = nn.Parameter(torch.tensor(raw_alpha_val, device=device, dtype=dtype))
        self.raw_sigma = nn.Parameter(torch.tensor(raw_sigma_val, device=device, dtype=dtype))

        self.z: torch.Tensor | None = None
        self._step_index: int = 0
        self._recent_arrivals: list[torch.Tensor] = []

    def _apply(self, fn):
        super()._apply(fn)
        if self.z is not None and torch.is_tensor(self.z):
            self.z = fn(self.z)
        if self._recent_arrivals:
            self._recent_arrivals = [fn(a) for a in self._recent_arrivals]
        return self

    @property
    def alpha(self) -> torch.Tensor:
        """AR(1) persistence parameter in ``(0, 1)``."""
        return torch.sigmoid(self.raw_alpha)

    @property
    def sigma_z(self) -> torch.Tensor:
        """Innovation standard deviation ``softplus(raw_sigma) + 1e-6``."""
        return F.softplus(self.raw_sigma) + self._SIGMA_EPS

    @property
    def stationary_var(self) -> torch.Tensor:
        """Stationary latent variance :math:`v_0 = \\sigma_z^2 / (1 - \\alpha^2)`."""
        a = self.alpha
        return self.sigma_z.pow(2) / (1.0 - a.pow(2))

    @property
    def stationary_std(self) -> torch.Tensor:
        """Stationary latent standard deviation :math:`\\sqrt{v_0}`."""
        a = self.alpha
        return self.sigma_z / torch.sqrt(1.0 - a.pow(2))

    @property
    def mu_tau(self) -> torch.Tensor:
        """Nominal delay :math:`\\tau_{\\min} + (\\tau_{\\max} - \\tau_{\\min})\\operatorname{sigmoid}(\\mu_z)` in frames."""
        return self.z_to_delay(self.mu_z)

    def z_to_delay(self, z: torch.Tensor, stall=None) -> torch.Tensor:
        """Map unconstrained latent ``z`` smoothly into ``[tau_min, tau_max]`` frames (+ optional non-negative ``stall``)."""
        d = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(z)
        if stall is not None:
            st = (
                stall.to(device=d.device, dtype=d.dtype)
                if torch.is_tensor(stall)
                else torch.tensor(stall, device=d.device, dtype=d.dtype)
            )
            d = d + st.clamp_min(0.0)
        return d

    def delay_to_z(self, delay) -> torch.Tensor:
        """Inverse map from ``delay`` in ``(tau_min, tau_max)`` frames to latent ``z``."""
        d_t = (
            delay.to(device=self.mu_z.device, dtype=self.mu_z.dtype)
            if torch.is_tensor(delay)
            else torch.tensor(delay, device=self.mu_z.device, dtype=self.mu_z.dtype)
        )
        p = (d_t - self.tau_min) / (self.tau_max - self.tau_min)
        return torch.logit(p.clamp(1e-6, 1.0 - 1e-6))

    # Convenience aliases
    z_to_tau = z_to_delay
    tau_to_z = delay_to_z

    def preemption_weights(
        self,
        arrivals: torch.Tensor,
        *,
        sharpness: float | None = None,
        window: int | None = None,
    ) -> torch.Tensor:
        """Compute CACAO latest-frame-wins smooth preemption weights ``g_m`` for arrivals ``(*B, T)``."""
        eta = self.preempt_sharpness if sharpness is None else float(sharpness)
        T = arrivals.shape[-1]
        if T <= 1:
            return torch.ones_like(arrivals)
        W = self.preempt_window if window is None else int(window)
        max_offset = min(T - 1, W)

        log_g = torch.zeros_like(arrivals)
        for delta in range(1, max_offset + 1):
            diff = arrivals[..., delta:] - arrivals[..., :-delta]  # A_{m + delta} - A_m
            term = F.logsigmoid(eta * diff)
            log_g = log_g + F.pad(term, (0, delta), value=0.0)
        return torch.exp(log_g)

    def reset(self, z0=None, *, step_index: int = 0):
        """Reset stateful latent variable ``z`` and frame counter."""
        self.z = z0
        self._step_index = int(step_index)
        self._recent_arrivals = []
        return self

    def detach_state(self):
        """Detach stateful latent variable ``z`` from the autograd graph."""
        if self.z is not None:
            self.z = self.z.detach()
        if self._recent_arrivals:
            self._recent_arrivals = [a.detach() for a in self._recent_arrivals]
        return self

    def _draw_stalls(self, shape, device, dtype):
        if self.stall_prob <= 0.0 or self.stall_scale <= 0.0:
            return None
        mask = (torch.rand(shape, device=device, dtype=dtype) < self.stall_prob).to(dtype)
        u = torch.rand(shape, device=device, dtype=dtype).clamp(1e-6, 1.0)
        return mask * (-self.stall_scale * torch.log(u))

    def step(
        self,
        batch_size: int = 1,
        eps=None,
        *,
        t_index: int | None = None,
        stall=None,
        return_z: bool = False,
    ):
        """Advance the stateful AR(1) delay by one frame, returning ``(A_t, d_t)`` (or ``(A_t, d_t, z_t)``)."""
        if eps is None:
            shape = self.z.shape if self.z is not None else (int(batch_size),)
            eps_t = torch.randn(shape, device=self.mu_z.device, dtype=self.mu_z.dtype)
        else:
            eps_t = (
                eps.to(device=self.mu_z.device, dtype=self.mu_z.dtype)
                if torch.is_tensor(eps)
                else torch.tensor(eps, device=self.mu_z.device, dtype=self.mu_z.dtype)
            )

        if self.z is None:
            z_next = self.mu_z + self.stationary_std * eps_t
        else:
            a = self.alpha
            z_next = (1.0 - a) * self.mu_z + a * self.z + self.sigma_z * eps_t

        self.z = z_next
        eff_stall = stall if stall is not None else self._draw_stalls(z_next.shape, z_next.device, z_next.dtype)
        d_t = self.z_to_delay(z_next, stall=eff_stall)

        idx = self._step_index if t_index is None else int(t_index)
        self._step_index = idx + 1
        A_t = d_t + float(idx)
        return (A_t, d_t, z_next) if return_z else (A_t, d_t)

    def sample_trajectory(
        self,
        T: int,
        batch_size: int = 1,
        eps=None,
        *,
        t0: int = 0,
        stall_spikes=None,
        return_details: bool = False,
    ):
        """Sample a length-``T`` stationary AR(1) arrival and preemption trajectory (stateless).

        Does not mutate ``self.z``. Preserves full pathwise reparameterization
        gradients wrt ``(mu_z, raw_alpha, raw_sigma)`` and ``eps``.

        Returns
        -------
        tuple of torch.Tensor
            ``(arrivals, preemption_weights)`` of shape ``(*B, T)`` by default,
            or ``(arrivals, preemption_weights, delays, z)`` when ``return_details=True``.
        """
        if isinstance(T, bool) or int(T) != T or T < 1:
            raise ValueError(f"T must be an integer >= 1, got {T!r}")
        T = int(T)

        if eps is None:
            eps_t = torch.randn((int(batch_size), T), device=self.mu_z.device, dtype=self.mu_z.dtype)
        else:
            eps_t = (
                eps.to(device=self.mu_z.device, dtype=self.mu_z.dtype)
                if torch.is_tensor(eps)
                else torch.tensor(eps, device=self.mu_z.device, dtype=self.mu_z.dtype)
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
        eff_stalls = (
            stall_spikes
            if stall_spikes is not None
            else self._draw_stalls(z.shape, z.device, z.dtype)
        )
        d = self.z_to_delay(z, stall=eff_stalls)
        t_idx = torch.arange(t0, t0 + T, device=d.device, dtype=d.dtype)
        A = d + t_idx
        g = self.preemption_weights(A)
        if return_details:
            return A, g, d, z
        return A, g

    def forward(self, T=None, batch_size: int = 1, eps=None, **kwargs):
        """Step once when ``T is None``, or sample a length-``T`` trajectory otherwise."""
        if T is None:
            return self.step(batch_size=batch_size, eps=eps, **kwargs)
        return self.sample_trajectory(T, batch_size=batch_size, eps=eps, **kwargs)

    @staticmethod
    def _normalize_r(r, m: torch.Tensor) -> torch.Tensor:
        T = m.shape[-1]
        if T <= 1:
            return torch.zeros((*m.shape[:-1], 0), device=m.device, dtype=m.dtype)
        if r is None:
            return torch.zeros((*m.shape[:-1], T - 1), device=m.device, dtype=m.dtype)
        r_t = (
            r.to(device=m.device, dtype=m.dtype)
            if torch.is_tensor(r)
            else torch.tensor(r, device=m.device, dtype=m.dtype)
        )
        if r_t.ndim == 0:
            r_t = r_t.expand((*m.shape[:-1], T - 1))
        elif r_t.shape == (*m.shape[:-1], T - 1):
            pass
        elif r_t.shape == m.shape:
            r_t = r_t[..., 1:]
        else:
            raise ValueError(
                f"r must have shape {(*m.shape[:-1], T - 1)}, {tuple(m.shape)}, or scalar, "
                f"got {tuple(r_t.shape)}"
            )
        if torch.any(r_t.abs() >= 1.0):
            raise ValueError("Markov lag-1 correlation parameters r must satisfy |r| < 1.")
        return r_t

    def posterior_marginal_variance(self, s: torch.Tensor, r=None) -> torch.Tensor:
        """Compute marginal variances ``v_t^(q)`` of the tridiagonal Markov Gaussian posterior in :math:`O(T)`."""
        T = s.shape[-1]
        r_t = self._normalize_r(r, s)
        s_sq = s.pow(2)
        v_cur = s_sq[..., 0]
        vs = [v_cur]
        for t in range(1, T):
            rt = r_t[..., t - 1]
            v_cur = (rt * rt) * v_cur + s_sq[..., t]
            vs.append(v_cur)
        return torch.stack(vs, dim=-1)

    def sample_posterior(
        self,
        m: torch.Tensor,
        s: torch.Tensor,
        r=None,
        xi=None,
        *,
        t0: int = 0,
        return_arrivals: bool = False,
    ):
        """Reparameterized sample from the tridiagonal Markov Gaussian variational posterior.

        .. math::

            z_0 = m_0 + s_0 \\xi_0, \\qquad
            z_t = m_t + r_t (z_{t-1} - m_{t-1}) + s_t \\xi_t \\quad (t \\ge 1).
        """
        if not torch.is_tensor(m) or not torch.is_tensor(s) or m.shape != s.shape:
            raise ValueError("m and s must be tensors of identical shape (*B, T).")
        T = m.shape[-1]
        r_t = self._normalize_r(r, m)
        if xi is None:
            xi_t = torch.randn_like(m)
        else:
            xi_t = (
                xi.to(device=m.device, dtype=m.dtype)
                if torch.is_tensor(xi)
                else torch.tensor(xi, device=m.device, dtype=m.dtype)
            )
            if xi_t.shape != m.shape:
                raise ValueError(f"xi shape {tuple(xi_t.shape)} must match m shape {tuple(m.shape)}")

        z_prev = m[..., 0] + s[..., 0] * xi_t[..., 0]
        zs = [z_prev]
        for t in range(1, T):
            z_cur = m[..., t] + r_t[..., t - 1] * (z_prev - m[..., t - 1]) + s[..., t] * xi_t[..., t]
            zs.append(z_cur)
            z_prev = z_cur
        z = torch.stack(zs, dim=-1)
        if not return_arrivals:
            return z
        d = self.z_to_delay(z)
        t_idx = torch.arange(t0, t0 + T, device=d.device, dtype=d.dtype)
        A = d + t_idx
        g = self.preemption_weights(A)
        return z, A, g

    def kl_divergence(self, m: torch.Tensor, s: torch.Tensor, r=None) -> torch.Tensor:
        """Exact closed-form :math:`O(T)` KL divergence :math:`\\operatorname{KL}(q_{\\text{Markov}} \\,\\|\\, p_{\\text{AR(1)}})`.

        Evaluates the chain-rule KL between the tridiagonal Markov Gaussian
        variational posterior parameterized by ``(m, s, r)`` (defaulting to
        mean-field ``r = 0`` when ``r is None``) and this stationary AR(1) prior:

        .. math::

            \\operatorname{KL}(q_{\\text{Markov}} \\,\\|\\, p_{\\text{AR(1)}})
            = \\frac{1}{2}\\!\\left[\\log\\frac{v_0}{s_0^2}
              + \\frac{s_0^2 + (m_0 - \\mu_z)^2}{v_0} - 1\\right]
            + \\frac{1}{2}\\sum_{t=1}^{T-1}\\!\\left[\\log\\frac{\\sigma_z^2}{s_t^2}
              + \\frac{s_t^2 + (r_t - \\alpha)^2 v_{t-1}^{(q)}
                + (m_t - \\mu_z - \\alpha(m_{t-1} - \\mu_z))^2}{\\sigma_z^2} - 1\\right].

        Parameters
        ----------
        m : torch.Tensor
            Marginal variational mean trajectory of shape ``(*B, T)``.
        s : torch.Tensor
            Strictly positive conditional innovation std trajectory ``(*B, T)``.
        r : torch.Tensor or float, optional
            Lag-1 conditional regression weights ``|r_t| < 1`` of shape
            ``(*B, T - 1)``, ``(*B, T)`` (uses ``r[..., 1:]``), or scalar.
            Defaults to zeros (diagonal Gaussian) if ``None``.

        Returns
        -------
        torch.Tensor
            Exact KL divergence of shape ``(*B,)`` (scalar for 1-D input).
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

        T = m.shape[-1]
        r_t = self._normalize_r(r, m)
        a = self.alpha.to(device=m.device, dtype=m.dtype)
        mu = self.mu_z.to(device=m.device, dtype=m.dtype)
        sigma2 = self.sigma_z.to(device=m.device, dtype=m.dtype).pow(2)
        v0 = sigma2 / (1.0 - a.pow(2))

        s0_sq = s[..., 0].pow(2)
        kl = 0.5 * (torch.log(v0 / s0_sq) + (s0_sq + (m[..., 0] - mu).pow(2)) / v0 - 1.0)

        if T > 1:
            v_q = self.posterior_marginal_variance(s, r_t)  # (*B, T)
            v_prev = v_q[..., :-1]
            s_curr_sq = s[..., 1:].pow(2)
            diff_m = (m[..., 1:] - mu) - a * (m[..., :-1] - mu)
            diff_r = r_t - a
            kl_trans = 0.5 * (
                torch.log(sigma2 / s_curr_sq)
                + (s_curr_sq + diff_r.pow(2) * v_prev + diff_m.pow(2)) / sigma2
                - 1.0
            )
            kl = kl + kl_trans.sum(dim=-1)

        return kl


# ---------------------------------------------------------------------------
# Physical-time C^1 Hermite epoch schedule & 1st-order tangent IF interpolation
# ---------------------------------------------------------------------------


def _nonuniform_cubic_hermite_interp(times: torch.Tensor, values: torch.Tensor, t_query: torch.Tensor) -> torch.Tensor:
    """Evaluate physical-time :math:`C^1` non-uniform cubic Hermite spline along dim 0.

    Given strictly increasing knots ``times`` ``(K,)`` and knot values ``values``
    ``(K, *S)``, computes physical-time tangents

    .. math::

        m_j = \\frac{h_j \\Delta_{j-1} + h_{j-1} \\Delta_j}{h_{j-1} + h_j} \\quad (1 \\le j \\le K - 2),
        \\qquad m_0 = \\Delta_0, \\quad m_{K-1} = \\Delta_{K-2},

    with :math:`h_j = t_{j+1} - t_j` and :math:`\\Delta_j = (\\theta_{j+1} - \\theta_j)/h_j`,
    reproducing any linear drift identically across arbitrary non-uniform spacing
    and guaranteeing continuous physical-time derivatives :math:`d\\theta/dt` at
    every interior knot.
    """
    K = times.shape[0]
    trail_shape = values.shape[1:]
    q_shape = t_query.shape

    if K == 1:
        if t_query.ndim == 0:
            return values[0]
        return values[0].unsqueeze(0).expand(*q_shape, *trail_shape)

    t_clamped = t_query.clamp(min=times[0], max=times[-1])
    flat = t_clamped.reshape(-1)
    j = (torch.searchsorted(times, flat, right=True) - 1).clamp(0, K - 2)

    h = times[1:] - times[:-1]  # (K - 1,)
    h_view = h.view(K - 1, *([1] * len(trail_shape)))
    delta = (values[1:] - values[:-1]) / h_view  # (K - 1, *S)

    if K == 2:
        s = (flat - times[0]) / h[0]
        s_v = s.view(-1, *([1] * len(trail_shape)))
        out = values[0].unsqueeze(0) + s_v * (values[1] - values[0]).unsqueeze(0)
        return out.reshape(*q_shape, *trail_shape)

    # Interior tangents m_1 .. m_{K-2} and boundary tangents m_0 = Delta_0, m_{K-1} = Delta_{K-2}
    h_prev = h_view[:-1]  # h_{j-1}
    h_next = h_view[1:]   # h_j
    m_mid = (h_next * delta[:-1] + h_prev * delta[1:]) / (h_prev + h_next)
    m = torch.cat((delta[0:1], m_mid, delta[-1:]), dim=0)  # (K, *S)

    t0 = times[j]
    hj = h[j]
    s = (flat - t0) / hj
    s2 = s * s
    s3 = s2 * s

    h00 = (2.0 * s3 - 3.0 * s2 + 1.0).view(-1, *([1] * len(trail_shape)))
    h10 = (s3 - 2.0 * s2 + s).view(-1, *([1] * len(trail_shape)))
    h01 = (-2.0 * s3 + 3.0 * s2).view(-1, *([1] * len(trail_shape)))
    h11 = (s3 - s2).view(-1, *([1] * len(trail_shape)))
    hj_v = hj.view(-1, *([1] * len(trail_shape)))

    y0 = values[j]
    y1 = values[j + 1]
    m0 = m[j]
    m1 = m[j + 1]

    out = h00 * y0 + h10 * (hj_v * m0) + h01 * y1 + h11 * (hj_v * m1)
    return out.reshape(*q_shape, *trail_shape)


class DMEpochSchedule(nn.Module):
    """Piecewise-constant epoch parameterization of time-varying DM physics.

    Stores ``K`` epoch states for any selected subset of DM spatial and dynamic
    parameters (``rotationAngle``, ``grid_shift`` or ``shiftX``/``shiftY``,
    ``radialScaling``, ``tangentialScaling``, ``anamorphosisAngle``, ``sign``,
    ``moffatParameter``, ``mechCoupling``, ``tau_rise``, ``creep_alpha``, and
    ``creep_tau``). Evaluating an epoch calls ``dm.MakeZonalModes()`` **once**
    to build ``IF_k`` ``(totalAct, Nres, Nres)`` in meters per unit command on
    the active autograd graph without mutating ``dm``'s own parameters.

    Post-fit continuous evaluation via :meth:`at_time` applies physical-time
    :math:`C^1` non-uniform cubic Hermite interpolation directly in physical
    units, guaranteeing exact linear-drift reproduction and continuous time
    derivatives across arbitrary non-uniform ``epoch_times``. Intra-epoch
    surfaces can also be evaluated without rebuilding ``MakeZonalModes()`` via
    1st-order tangent IF interpolation (:meth:`cache_epoch_tangents`,
    :meth:`build_if_tangent`, :meth:`forward_at_time`).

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
        "tangentialScaling", "anamorphosisAngle", "mechCoupling", "tau_rise")``.
    epoch_times : sequence or torch.Tensor, optional
        Strictly increasing epoch center timestamps of length ``K`` (in seconds
        or frames). Derived from ``epoch_edges`` if omitted, or defaults to
        ``0, 1, ..., K - 1``.
    epoch_edges : sequence or torch.Tensor, optional
        Optional strictly increasing epoch boundary timestamps of length ``K + 1``.
    init_tau_rise : float, optional
        Initial 1st-order rise time in frames when ``"tau_rise"`` is active
        (default ``0.5``).
    init_creep_alpha : float, optional
        Initial Prony creep amplitude when ``"creep_alpha"`` is active (default ``0.05``).
    init_creep_tau : float, optional
        Initial Prony creep time constant in frames when ``"creep_tau"`` is active
        (default ``10.0``).
    per_actuator : bool, optional
        Whether ``sign`` / ``moffatParameter`` / ``mechCoupling`` are stored per
        actuator ``(K, totalAct)`` or globally tied ``(K, 1)``. Defaults to
        ``dm.per_actuator_calibration``.
    per_actuator_dynamics : bool, optional
        Whether ``tau_rise`` is stored per actuator ``(K, totalAct)`` or
        globally ``(K, 1)`` (default ``False``).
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
        "tau_rise",
        "creep_alpha",
        "creep_tau",
    )
    DEFAULT_ACTIVE_PARAMS = (
        "rotationAngle",
        "shiftX",
        "shiftY",
        "radialScaling",
        "tangentialScaling",
        "anamorphosisAngle",
        "mechCoupling",
        "tau_rise",
    )
    _PER_ACT_PARAMS = ("sign", "moffatParameter", "mechCoupling")
    _DYNAMIC_PARAMS = ("tau_rise", "creep_alpha", "creep_tau")

    def __init__(
        self,
        dm,
        num_epochs: int,
        active_params=None,
        *,
        epoch_times=None,
        epoch_edges=None,
        init_tau_rise: float = 0.5,
        init_creep_alpha: float = 0.05,
        init_creep_tau: float = 10.0,
        per_actuator=None,
        per_actuator_dynamics: bool = False,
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
        self.per_actuator_dynamics = bool(per_actuator_dynamics)

        active = tuple(self.DEFAULT_ACTIVE_PARAMS if active_params is None else active_params)
        unknown = [p for p in active if p not in self.VALID_PARAMS]
        if unknown:
            raise ValueError(f"Unknown DM epoch parameter(s): {unknown}. Valid: {self.VALID_PARAMS}")
        if "grid_shift" in active and ("shiftX" in active or "shiftY" in active):
            raise ValueError("Specify either 'grid_shift' or 'shiftX'/'shiftY', not both.")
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

        if init_tau_rise <= 0.0:
            raise ValueError(f"init_tau_rise must be > 0, got {init_tau_rise}")
        if init_creep_alpha <= 0.0:
            raise ValueError(f"init_creep_alpha must be > 0, got {init_creep_alpha}")
        if init_creep_tau <= 0.0:
            raise ValueError(f"init_creep_tau must be > 0, got {init_creep_tau}")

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
            elif name == "tau_rise":
                d_shape = (self.total_act,) if self.per_actuator_dynamics else (1,)
                base = torch.full(d_shape, _inv_softplus(float(init_tau_rise)), device=device, dtype=dtype)
            elif name == "creep_alpha":
                base = torch.full((1,), _inv_softplus(float(init_creep_alpha)), device=device, dtype=dtype)
            elif name == "creep_tau":
                base = torch.full((1,), _inv_softplus(float(init_creep_tau)), device=device, dtype=dtype)
            else:  # pragma: no cover - guarded by VALID_PARAMS check
                raise ValueError(name)

            stacked = base.unsqueeze(0).expand(K, *base.shape).clone()
            params[name] = nn.Parameter(stacked)

        self.epoch_params = params
        self._tangent_cache = None

    @property
    def dm(self):
        """Underlying :class:`AI4AO.DeformableMirror` reference."""
        return self._dm_holder[0]

    def _invalidate_tangent_cache(self):
        self._tangent_cache = None

    def _apply(self, fn):
        super()._apply(fn)
        if hasattr(self, "epoch_times") and torch.is_tensor(self.epoch_times):
            self.epoch_times = fn(self.epoch_times)
        if getattr(self, "epoch_edges", None) is not None and torch.is_tensor(self.epoch_edges):
            self.epoch_edges = fn(self.epoch_edges)
        if getattr(self, "_tangent_cache", None) is not None:
            cache = self._tangent_cache
            self._tangent_cache = {
                "ifs": fn(cache["ifs"]),
                "phys": {k: fn(v) for k, v in cache["phys"].items()},
                "jacs": {k: fn(v) for k, v in cache["jacs"].items()},
            }
        return self

    def _to_raw(self, name: str, physical):
        """Convert physical-unit tensor/values for ``name`` to native scaled space."""
        dm = self.dm
        ref = self.epoch_params[name]
        val = torch.as_tensor(physical, device=ref.device, dtype=ref.dtype)
        if name in ("rotationAngle", "anamorphosisAngle"):
            return val / 180.0
        if name in ("radialScaling", "tangentialScaling"):
            return val / 10.0
        if name in ("shiftX", "shiftY"):
            return val * (dm.Nres / dm.D) / 5.0
        if name == "grid_shift":
            return val / 5.0
        if name == "sign":
            return val / 1e-6
        if name == "moffatParameter":
            if torch.any(val <= 0):
                raise ValueError("moffatParameter must be strictly positive.")
            return torch.log(val)
        if name == "mechCoupling":
            if torch.any(val <= 0) or torch.any(val >= 1):
                raise ValueError("mechCoupling must lie strictly in (0, 1).")
            return torch.logit(val)
        if name in self._DYNAMIC_PARAMS:
            if torch.any(val <= 0):
                raise ValueError(f"{name} must be strictly positive.")
            flat = [_inv_softplus(float(v)) for v in val.detach().cpu().reshape(-1)]
            return torch.tensor(flat, device=ref.device, dtype=ref.dtype).reshape(val.shape)
        raise ValueError(f"Unknown parameter name {name!r}")

    def _to_physical(self, name: str, raw):
        """Convert native scaled tensor ``raw`` back to physical units."""
        dm = self.dm
        if name in ("rotationAngle", "anamorphosisAngle"):
            return raw * 180.0
        if name in ("radialScaling", "tangentialScaling"):
            return raw * 10.0
        if name in ("shiftX", "shiftY"):
            return raw * (5.0 * dm.D / dm.Nres)
        if name == "grid_shift":
            return raw * 5.0
        if name == "sign":
            return raw * 1e-6
        if name == "moffatParameter":
            return torch.exp(raw)
        if name == "mechCoupling":
            return torch.sigmoid(raw)
        if name in self._DYNAMIC_PARAMS:
            return F.softplus(raw)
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
        self._invalidate_tangent_cache()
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

    def epoch_tau_rise(self, k: int):
        """Return epoch ``k``'s rise time ``tau_rise`` (frames), or ``None`` if inactive."""
        if "tau_rise" not in self.epoch_params:
            return None
        return F.softplus(self.epoch_params["tau_rise"][k])

    def epoch_dynamics(self, k: int) -> dict[str, torch.Tensor]:
        """Return active dynamic parameters (``tau_rise``, ``creep_alpha``, ``creep_tau``) for epoch ``k``."""
        out = {}
        for name in self._DYNAMIC_PARAMS:
            if name in self.epoch_params:
                out[name] = F.softplus(self.epoch_params[name][k])
        return out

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
        """Build epoch ``k``'s influence functions ``IF_k`` ``(totalAct, Nres, Nres)`` once."""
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
        """Map actuator commands ``(..., totalAct)`` in epoch ``k`` to OPD ``(..., Nres, Nres)`` in meters."""
        if IF_k is None:
            IF_k = self.build_epoch_if(k)
        return torch.einsum("...c,cwh->...wh", a_epoch, IF_k)

    def forward(self, k: int, a_epoch):
        """Alias for :meth:`forward_epoch`."""
        return self.forward_epoch(k, a_epoch)

    def apply_to_dm(self, k: int):
        """Copy epoch ``k``'s active spatial parameters onto ``self.dm`` under ``no_grad`` and rebuild ``IF``."""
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
        """Random-walk smoothness penalty across adjacent epochs in native scaled space."""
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
        """Evaluate physical-time :math:`C^1` non-uniform cubic Hermite trajectories at time(s) ``t``.

        Interpolation is performed directly in physical units so linear ramps
        reproduce identically across arbitrary non-uniform ``epoch_times`` even
        for bounded parameters with nonlinear raw transforms.

        Parameters
        ----------
        t : float or torch.Tensor
            Scalar or tensor of timestamps in the same units as ``epoch_times``.
        params : sequence of str, optional
            Subset of active parameter names to evaluate (defaults to all ``active_params``).

        Returns
        -------
        dict[str, torch.Tensor]
            Mapping from parameter name to interpolated physical-unit tensor.
        """
        times = self.epoch_times
        t_tensor = (
            t.to(device=times.device, dtype=times.dtype)
            if torch.is_tensor(t)
            else torch.as_tensor(t, device=times.device, dtype=times.dtype)
        )
        is_scalar = t_tensor.ndim == 0

        names = self.active_params if params is None else tuple(params)
        result = {}
        for name in names:
            if name not in self.epoch_params:
                raise KeyError(f"Parameter {name!r} is not active in this DMEpochSchedule.")
            phys_knots = self._to_physical(name, self.epoch_params[name])  # (K, *param_shape)
            phys = _nonuniform_cubic_hermite_interp(times, phys_knots, t_tensor)
            if name == "grid_shift":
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

    def _d_raw_d_phys(self, name: str, phys_val: torch.Tensor) -> torch.Tensor:
        """Derivative ``d(raw) / d(phys)`` evaluated at physical value ``phys_val``."""
        dm = self.dm
        if name in ("rotationAngle", "anamorphosisAngle"):
            return torch.full_like(phys_val, 1.0 / 180.0)
        if name in ("radialScaling", "tangentialScaling"):
            return torch.full_like(phys_val, 1.0 / 10.0)
        if name in ("shiftX", "shiftY"):
            return torch.full_like(phys_val, (dm.Nres / dm.D) / 5.0)
        if name == "grid_shift":
            return torch.full_like(phys_val, 1.0 / 5.0)
        if name == "sign":
            return torch.full_like(phys_val, 1.0 / 1e-6)
        if name == "moffatParameter":
            return 1.0 / phys_val
        if name == "mechCoupling":
            return 1.0 / (phys_val * (1.0 - phys_val))
        raise ValueError(f"Parameter {name!r} is not a spatial DM parameter.")

    def cache_epoch_tangents(self):
        """Precompute epoch influence functions ``IF_k`` and physical parameter Jacobians ``d(IF_k)/d(theta_p)``.

        Uses forward-mode AD (``torch.autograd.forward_ad``) once per epoch per
        active spatial parameter so subsequent :meth:`build_if_tangent` and
        :meth:`forward_at_time` queries never invoke ``MakeZonalModes()``.
        """
        dm = self.dm
        spatial_names = [n for n in self.active_params if n not in self._DYNAMIC_PARAMS]
        ifs_list = []
        phys_dict: dict[str, list[torch.Tensor]] = {n: [] for n in spatial_names}
        jacs_dict: dict[str, list[torch.Tensor]] = {n: [] for n in spatial_names}

        for k in range(self.num_epochs):
            with torch.no_grad():
                if_k = self.build_epoch_if(k).detach()
            ifs_list.append(if_k)

            base_overrides = {key: val.detach() for key, val in self._epoch_dm_overrides(k).items()}
            saved_params = {key: dm._parameters[key] for key in base_overrides}
            saved_if = dm.IF
            saved_per_act = dm._per_actuator_calibration

            try:
                for name in spatial_names:
                    phys_k = self._to_physical(name, self.epoch_params[name][k].detach())
                    phys_dict[name].append(phys_k)
                    d_raw = self._d_raw_d_phys(name, phys_k)

                    def _jvp_for_dm_key(dm_key: str, tangent_raw: torch.Tensor):
                        with fwAD.dual_level():
                            for ov_k, ov_v in base_overrides.items():
                                dm._parameters[ov_k] = ov_v
                            dm._parameters[dm_key] = fwAD.make_dual(base_overrides[dm_key], tangent_raw)
                            dm._per_actuator_calibration = self.per_actuator
                            dm.MakeZonalModes()
                            _, j_if = fwAD.unpack_dual(dm.IF)
                        return torch.zeros_like(if_k) if j_if is None else j_if.detach()

                    if name in ("rotationAngle", "anamorphosisAngle", "radialScaling", "tangentialScaling"):
                        jac = _jvp_for_dm_key(f"_{name}", d_raw.reshape_as(base_overrides[f"_{name}"]))
                        jacs_dict[name].append(jac)  # (C, H, W)
                    elif name == "shiftX":
                        t_gs = torch.zeros_like(base_overrides["_grid_shift"])
                        t_gs[:, 0, 0, 0] = d_raw.reshape(-1)
                        jacs_dict[name].append(_jvp_for_dm_key("_grid_shift", t_gs))
                    elif name == "shiftY":
                        t_gs = torch.zeros_like(base_overrides["_grid_shift"])
                        t_gs[:, 1, 0, 0] = d_raw.reshape(-1)
                        jacs_dict[name].append(_jvp_for_dm_key("_grid_shift", t_gs))
                    elif name == "grid_shift":
                        t_x = torch.zeros_like(base_overrides["_grid_shift"])
                        t_x[:, 0, 0, 0] = d_raw[:, 0, 0, 0]
                        t_y = torch.zeros_like(base_overrides["_grid_shift"])
                        t_y[:, 1, 0, 0] = d_raw[:, 1, 0, 0]
                        jx = _jvp_for_dm_key("_grid_shift", t_x)
                        jy = _jvp_for_dm_key("_grid_shift", t_y)
                        jacs_dict[name].append(torch.stack((jx, jy), dim=0))  # (2, C, H, W)
                    elif name in self._PER_ACT_PARAMS:
                        t_pa = d_raw.expand(self.total_act) if d_raw.shape == (1,) else d_raw
                        # Each actuator's IF[c] depends only on its own entry, so a single JVP gives all c!
                        jacs_dict[name].append(_jvp_for_dm_key(f"_{name}", t_pa))
                    else:  # pragma: no cover
                        raise ValueError(name)
            finally:
                for key, orig in saved_params.items():
                    dm._parameters[key] = orig
                dm._per_actuator_calibration = saved_per_act
                dm.IF = saved_if

        self._tangent_cache = {
            "ifs": torch.stack(ifs_list, dim=0),  # (K, C, H, W)
            "phys": {n: torch.stack(v, dim=0) for n, v in phys_dict.items()},
            "jacs": {n: torch.stack(v, dim=0) for n, v in jacs_dict.items()},
        }
        return self

    def build_if_tangent(self, t):
        """Evaluate smooth 1st-order tangent-interpolated ``IF(t)`` without calling ``MakeZonalModes()``.

        Uses a :math:`C^1` Hermite-blended two-endpoint Taylor expansion across
        each epoch interval :math:`[t_j, t_{j+1}]`:

        .. math::

            \\text{IF}_{\\text{tan}}(t) = (1 - w(s))\\,T_j(t) + w(s)\\,T_{j+1}(t),
            \\qquad w(s) = 3s^2 - 2s^3,

        where :math:`T_k(t) = \\text{IF}_k + \\sum_p (\\theta_p(t) - \\theta_{k,p}) J_{k,p}`.
        """
        if self._tangent_cache is None:
            self.cache_epoch_tangents()
        cache = self._tangent_cache
        ifs = cache["ifs"]       # (K, C, H, W)
        phys_k = cache["phys"]   # name -> (K, *p_shape)
        jacs = cache["jacs"]     # name -> (K, [2,] C, H, W)

        times = self.epoch_times
        t_tensor = (
            t.to(device=times.device, dtype=times.dtype)
            if torch.is_tensor(t)
            else torch.as_tensor(t, device=times.device, dtype=times.dtype)
        )
        is_scalar = t_tensor.ndim == 0
        flat_t = t_tensor.reshape(-1)  # (N,)
        N = flat_t.shape[0]
        K = self.num_epochs

        spatial_names = list(phys_k.keys())
        theta_t = self.at_time(flat_t, params=spatial_names) if spatial_names else {}

        def _taylor_at(epoch_idx: torch.Tensor) -> torch.Tensor:
            # epoch_idx: (N,) -> returns (N, C, H, W)
            out = ifs[epoch_idx]
            for name in spatial_names:
                if name == "grid_shift":
                    # theta_t["grid_shift"]: (N, 2); phys_k["grid_shift"]: (K, 1, 2, 1, 1)
                    pk = phys_k[name][epoch_idx].squeeze(-1).squeeze(-1).squeeze(-2)  # (N, 2)
                    dt_val = theta_t[name] - pk  # (N, 2)
                    jk = jacs[name][epoch_idx]   # (N, 2, C, H, W)
                    out = out + dt_val[:, 0].view(N, 1, 1, 1) * jk[:, 0] + dt_val[:, 1].view(N, 1, 1, 1) * jk[:, 1]
                elif name in self._PER_ACT_PARAMS and self.per_actuator:
                    # theta_t[name]: (N, C), phys_k[name]: (K, C), jacs[name]: (K, C, H, W)
                    dt_val = theta_t[name] - phys_k[name][epoch_idx]  # (N, C)
                    out = out + dt_val.view(N, self.total_act, 1, 1) * jacs[name][epoch_idx]
                else:
                    # scalar per epoch: theta_t[name]: (N,), phys_k[name]: (K, 1)
                    pk = phys_k[name][epoch_idx].reshape(N)
                    dt_val = theta_t[name].reshape(N) - pk
                    out = out + dt_val.view(N, 1, 1, 1) * jacs[name][epoch_idx]
            return out

        if K == 1:
            idx0 = torch.zeros((N,), device=times.device, dtype=torch.long)
            if_flat = _taylor_at(idx0)
        else:
            t_clamped = flat_t.clamp(min=times[0], max=times[-1])
            j = (torch.searchsorted(times, t_clamped, right=True) - 1).clamp(0, K - 2)
            s = (t_clamped - times[j]) / (times[j + 1] - times[j])
            w = (3.0 * s * s - 2.0 * s * s * s).view(N, 1, 1, 1)
            t_left = _taylor_at(j)
            t_right = _taylor_at(j + 1)
            if_flat = (1.0 - w) * t_left + w * t_right

        if is_scalar:
            return if_flat.squeeze(0)  # (C, H, W)
        return if_flat.reshape(*t_tensor.shape, *ifs.shape[1:])

    def forward_at_time(self, t, a: torch.Tensor) -> torch.Tensor:
        """Map actuator commands ``a`` to OPD in meters at timestamp(s) ``t`` using tangent IF interpolation.

        Supports:
        - scalar ``t`` with ``a`` of shape ``(*B, totalAct)`` -> ``(*B, Nres, Nres)``,
        - 1-D ``t`` of shape ``(B,)`` with ``a`` of shape ``(B, totalAct)`` -> ``(B, Nres, Nres)``,
        - 1-D ``t`` of shape ``(T,)`` with ``a`` of shape ``(B, T, totalAct)`` -> ``(B, T, Nres, Nres)``.
        """
        if_t = self.build_if_tangent(t)
        if if_t.ndim == 3:
            return torch.einsum("...c,cwh->...wh", a, if_t)
        if if_t.ndim == 4 and a.ndim == 2 and a.shape[0] == if_t.shape[0]:
            return torch.einsum("bc,bcwh->bwh", a, if_t)
        if if_t.ndim == 4 and a.ndim == 3 and a.shape[1] == if_t.shape[0]:
            return torch.einsum("btc,tcwh->btwh", a, if_t)
        raise ValueError(
            f"Incompatible shapes for forward_at_time: IF(t)={tuple(if_t.shape)}, a={tuple(a.shape)}"
        )


__all__ = [
    "catmull_rom_weights",
    "catmull_rom_interp",
    "ZOHExposureOutput",
    "MarkovZOHActuatorEngine",
    "DropStaleRTCDelay",
    "DMEpochSchedule",
]
