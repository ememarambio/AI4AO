# -*- coding: utf-8 -*-
"""
Power spectral densities (PSDs) and loop transfer functions of an AO system.

Shared by PhaseDataset (which synthesizes OPD screens from these PSDs) and
PSFModel/PSFDataset (which turn the residual PSD directly into a PSF). All
functions are pure and differentiable torch code.

Units: `VonKarmanPSD` is the phase PSD in rad^2 m^2 at the wavelength r0 is
quoted at; every other PSD here is an OPD PSD in m^2 m^2 (see the OPD-first
convention in .claude/CLAUDE.md). `GetAtmospherePSD` is the one exception: it
carries PhaseDataset's FFT-generator normalization (times dF^2 N^2).

Several formulas follow AOPERA (R. Fetick et al.,
https://gitlab.lam.fr/lam-grd-public/aopera) and maoppy
(https://gitlab.lam.fr/lam-grd-public/maoppy); each function says which.
"""
import math

import torch  # type: ignore[import]


# Wavelength at which r0 is conventionally quoted.
REFERENCE_WAVELENGTH = 500e-9

# Kolmogorov PSD constant, 0.023 r0^(-5/3) f^(-11/3).
KOLMOGOROV_CONSTANT = 0.023

_COMPLEX_DTYPES = {
    torch.float16: torch.complex32,
    torch.float32: torch.complex64,
    torch.float64: torch.complex128,
}


def _complex_dtype(real_dtype):
    """Complex dtype paired with ``real_dtype`` (e.g. float32 -> complex64, float64 -> complex128)."""
    return _COMPLEX_DTYPES.get(real_dtype, torch.complex64)


def _infer_dtype_and_device(*values, default_dtype=torch.float32, default_device="cpu"):
    """Infer working real dtype and device dynamically from tensor arguments.

    Python scalars do not force float64 promotion so float32 tensors on MPS
    stay float32/complex64, while float64 inputs on CPU/CUDA preserve float64/complex128.
    """
    dtype = None
    device = None
    for val in values:
        if isinstance(val, torch.Tensor):
            if device is None:
                device = val.device
            if val.is_floating_point():
                dtype = val.dtype if dtype is None else torch.promote_types(dtype, val.dtype)
            elif val.is_complex():
                real_dt = torch.empty((), dtype=val.dtype).real.dtype
                dtype = real_dt if dtype is None else torch.promote_types(dtype, real_dt)
    return (
        dtype if dtype is not None else default_dtype,
        device if device is not None else torch.device(default_device),
    )


def _as_real_tensor(val, dtype, device):
    """Convert ``val`` to a real tensor with target ``dtype`` and ``device`` preserving autograd."""
    if isinstance(val, torch.Tensor):
        return val.to(dtype=dtype, device=device)
    return torch.tensor(val, dtype=dtype, device=device)


def _unnormalized_sinc(u):
    """Smooth, Taylor-safe ``sin(u) / u`` with exact finite derivatives at ``u = 0``."""
    small = u.abs() < 1e-3
    u_safe = torch.where(small, torch.ones_like(u), u)
    u2 = u * u
    taylor = 1.0 - u2 * (1.0 / 6.0 - u2 * (1.0 / 120.0 - u2 / 5040.0))
    exact = torch.sin(u_safe) / u_safe
    return torch.where(small, taylor, exact)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def GetSpatialFrequencies(D, resolution, device="cpu", dtype=torch.float32):
    """
    Computes the spatial frequencies of an FFT grid.

    Args:
        D (float): Physical extent of the grid (m); the frequency step is 1/D.
        resolution (int): Number of samples along each axis.
        device: Torch device for the output grids.
        dtype: Floating-point dtype for the output grids (default ``torch.float32``).

    Returns:
        tuple:
            - dF (float): Frequency step size (1/m)
            - fx (torch array): Spatial frequencies along dim -2 ("ij" meshgrid)
            - fy (torch array): Spatial frequencies along dim -1

    Zero frequency sits at index resolution // 2 for both odd and even
    resolutions (fftshift convention).
    """
    dF = 1 / (D)
    fx = (
        torch.arange(resolution, dtype=dtype, device=device) - resolution // 2
    ) * dF
    [fx, fy] = torch.meshgrid(fx, fx, indexing="ij")
    return dF, fx, fy


def CenterCrop(x, size):
    """Crops the central size x size window of the last two dims, keeping the
    element at index N // 2 at index size // 2 (the fftshift center of both)."""
    N = x.shape[-1]
    start = N // 2 - size // 2
    return x[..., start:start + size, start:start + size]


# ---------------------------------------------------------------------------
# Atmosphere
# ---------------------------------------------------------------------------

def VonKarmanPSD(fsqr, r0, L0, f_slope=11.0 / 6.0):
    """
    Physical von Karman phase PSD, in rad^2 m^2 at the wavelength r0 is quoted
    at. Zero at f = 0 (piston).

    Args:
        fsqr (torch array): Squared spatial frequency (1/m^2).
        r0 (float or torch array): Fried parameter (m), broadcastable to fsqr.
        L0 (float or torch array): Outer scale (m), broadcastable to fsqr.
        f_slope (float): PSD exponent (11/6 for Kolmogorov).
    """
    l0 = 1e-10  # inner scale (m); effectively no inner-scale cutoff
    fm = 5.92 / l0 / (2 * torch.pi)
    f0 = 1 / L0
    psd = (
        KOLMOGOROV_CONSTANT
        * r0 ** (-5 / 3)
        / (fsqr + f0**2) ** (f_slope)
        * torch.exp(-fsqr / fm**2)
    )
    return torch.where(fsqr == 0, torch.zeros_like(psd), psd)


def VonKarmanOPDPSD(fsqr, r0, L0, f_slope=11.0 / 6.0):
    """Von Karman PSD as an OPD PSD (m^2 m^2), wavelength-independent. r0 is
    the Fried parameter at REFERENCE_WAVELENGTH (500 nm)."""
    return VonKarmanPSD(fsqr, r0, L0, f_slope) * (REFERENCE_WAVELENGTH / (2 * torch.pi)) ** 2


def GetAtmospherePSD(fsqr, dF, r0, L0, f_slope=11.0 / 6.0):
    """
    Von Karman phase PSD in PhaseDataset's FFT-generator normalization: the
    physical PSD (VonKarmanPSD, rad^2 m^2) times dF^2 * resolution^2, so that
    fft2(sqrt(PSD) * complex white noise, norm="ortho") has the right variance.

    Args:
        fsqr (torch array): Squared spatial frequency (1/m^2), (..., N, N)
        dF (float): Frequency step size (1/m)
        r0 (float): Fried parameter (m)
        L0 (float): Outer scale of turbulence (m)
        f_slope (float): PSD exponent (11/6 for Kolmogorov)

    Returns:
        torch array: Generator-normalized atmospheric phase PSD
    """
    resolution = fsqr.shape[-1]
    return VonKarmanPSD(fsqr, r0, L0, f_slope) * dF**2 * resolution**2


def VonKarmanTail(r0, f_max):
    """OPD variance (m^2) of the Kolmogorov PSD outside the disk ``|f| > f_max``,
    0.023 (6 pi / 5) r0^(-5/3) f_max^(-5/3), with L0 neglected. Source:
    maoppy Psfao.psd ("integral to infinity")."""
    phase = KOLMOGOROV_CONSTANT * 6 * torch.pi / 5 * r0 ** (-5 / 3) * f_max ** (-5 / 3)
    return phase * (REFERENCE_WAVELENGTH / (2 * torch.pi)) ** 2


def GetAliasedAtmospherePSD(fx, fy, r0, L0, f_slope, pitch, n_shift=1):
    """
    Sum of the von Karman OPD PSD evaluated at every alias of (fx, fy) for a
    sampler of pitch `pitch` (m): sum over (i, j) in [-n, n]^2 \\ (0, 0) of
    Phi(fx - i / pitch, fy - j / pitch). Since the PSD is analytic it is
    evaluated directly at the shifted frequencies (no roll or interpolation,
    unlike AOPERA's psd_aliasing). Returns an OPD PSD (m^2 m^2).
    """
    out = 0.0
    fs = 1 / pitch
    for i in range(-n_shift, n_shift + 1):
        for j in range(-n_shift, n_shift + 1):
            if i == 0 and j == 0:
                continue
            fsqr = (fx - i * fs) ** 2 + (fy - j * fs) ** 2
            out = out + VonKarmanOPDPSD(fsqr, r0, L0, f_slope)
    return out


def PowerLawPSD(fsqr, exponent):
    """Unnormalized f^(-exponent) PSD, zero at f = 0."""
    safe = torch.where(fsqr > 0, fsqr, torch.ones_like(fsqr))
    return torch.where(fsqr > 0, safe ** (-exponent / 2), torch.zeros_like(fsqr))


def PistonFilter(fsqr, D):
    """1 - (2 J1(pi D f) / (pi D f))^2: removes the pupil-piston component of
    a PSD. Source: AOPERA aopsd.piston_filter."""
    x = torch.pi * D * torch.sqrt(fsqr)
    safe = torch.where(x > 0, x, torch.ones_like(x))
    airy = (2 * torch.special.bessel_j1(safe) / safe) ** 2
    return torch.where(x > 0, 1 - airy, torch.zeros_like(x))


# ---------------------------------------------------------------------------
# DM correction and loop transfer functions
# ---------------------------------------------------------------------------

def GetFittingPSD(fx, fy, dF, D, Nactuator, levelOfCorrection=1):
    """
    Computes a fitting power spectral density (PSD) filter, including both low-pass and high-pass components.

    Args:
        fx (torch array): Spatial frequency components in the x direction
        fy (torch array): Spatial frequency components in the y direction
        dF (float): Frequency step size
        D (float): Diameter of the telescope
        Nactuator (int): Number of actuators in the diameter of the deformable mirror
        levelOfCorrection (float, optional): Correction factor for high-pass filter (default is 1)

    Returns:
        torch array: High-pass filter for the fitting PSD, 1 - levelOfCorrection
        inside the square corrected band ``|fx|, |fy| < fc``, 1 outside.
    """
    # DM pitch is D / (Nactuator - 1) (see DeformableMirror.MakeActGrid)
    fc = (Nactuator - 1) / 2 / D

    low_pass_filter = (fx < fc) & (fy > -fc) & (fy < fc) & (fx > -fc)
    high_pass_filter = 1 - low_pass_filter * levelOfCorrection

    return high_pass_filter


def openLoopTransferFunction(freq, ao_freq, ki, leak, nb_frame_delay):
    """
    Return the temporal open loop transfer function for a integrator controller.
    Source: AOPERA (R. Fetick)

    Parameters
    ----------
    freq : torch.Tensor or float
        Array of temporal frequencies to evaluate the CLTF on.
    ao_freq : float
        The sampling temporal frequency of the AO loop.
    ki : float
        Integrator gain.
    leak : float
        Leaky integrator.
    nb_frame_delay : float
        Number of frame delay.
        Must include: RTC, pixel transfert, DM rise.
        Must not include: WFS integration, DM zero-order-hold.
    """
    dtype, device = _infer_dtype_and_device(freq, ao_freq, ki, leak, nb_frame_delay)
    freq_t = _as_real_tensor(freq, dtype, device)
    z = torch.exp(2j * math.pi * freq_t / ao_freq)  # pass from temporal frequency to z
    not_zero_issue = 1 - 1e-8  # avoid issue to divide by zero at leak/z = 1
    H = ki / (1 - not_zero_issue * leak / z)  # controller
    H = H / z ** (nb_frame_delay + 1)  # delay + WFS + zero order hold
    H = H * torch.sinc(freq_t / ao_freq)

    return H


def _LoopPolynomials(freq, ao_freq, ki, leak, nb_frame_delay):
    """Numerator and denominator of the open-loop transfer function,
    H_ol = plant / controller_den, with controller_den = 1 - leak / z and
    plant = ki z^-(d+1) sinc(f / F): the same H_ol as openLoopTransferFunction.

    The closed-loop and noise transfer functions are built from these two
    without ever forming H_ol, which is infinite at the pole of a leak-free
    integrator (leak = 1, z = 1, i.e. zero temporal frequency)."""
    dtype, device = _infer_dtype_and_device(freq, ao_freq, ki, leak, nb_frame_delay)
    freq_t = _as_real_tensor(freq, dtype, device)
    z = torch.exp(2j * math.pi * freq_t / ao_freq)
    controller_den = 1 - leak / z
    plant = ki * z ** (-(nb_frame_delay + 1)) * torch.sinc(freq_t / ao_freq)
    return controller_den, plant


def _s1_primitive(t, tau_m):
    """Exact integrated unit-step response S_1(t; tau_m) = int_0^{max(t,0)} (1 - exp(-xi/tau_m)) dxi.

    Smooth and overflow-free across all regimes:
    - t <= 0: 0
    - tau_m <= 1e-12 or t / tau_m > 45: t - tau_m (smooth across tau_m = 0 for gradcheck)
    - 0 < t / tau_m < 1e-2: Taylor-safe (t^2 / tau_m) * phi_2(t / tau_m) (no cancellation for large tau_m)
    - 1e-2 <= t / tau_m <= 45: t + tau_m * expm1(-t / tau_m)
    """
    pos = t > 0.0
    t_pos = torch.where(pos, t, torch.zeros_like(t))
    tiny_tau = tau_m <= 1e-12
    tau_safe = torch.where(tiny_tau, torch.ones_like(tau_m), tau_m)
    u = t_pos / tau_safe
    large_u = tiny_tau | (u > 45.0)
    small_u = (~large_u) & (u < 1e-2)

    u_safe_mid = torch.where(large_u | small_u, torch.ones_like(u), u)
    u_safe_small = torch.where(small_u, u, torch.zeros_like(u))

    # phi_2(u) = (u + expm1(-u)) / u^2 = 1/2 - u/6 + u^2/24 - ...
    phi2 = 0.5 - u_safe_small * (
        1.0 / 6.0
        - u_safe_small * (
            1.0 / 24.0
            - u_safe_small * (
                1.0 / 120.0
                - u_safe_small * (
                    1.0 / 720.0
                    - u_safe_small * (1.0 / 5040.0 - u_safe_small / 40320.0)
                )
            )
        )
    )
    val_small = t_pos * u_safe_small * phi2
    val_mid = t_pos + tau_safe * torch.expm1(-u_safe_mid)
    val_large = t_pos - tau_m

    val = torch.where(large_u, val_large, torch.where(small_u, val_small, val_mid))
    return torch.where(pos, val, torch.zeros_like(val))


def _exp_ce_2nd(t, sigma, q):
    """Overflow-free, branch-smooth (exp(-sigma*t)*C(t; q), exp(-sigma*t)*E(t; q)) for 2nd-order modes.

    Works uniformly across underdamped (q > 0), critically damped (|q * t^2| < 1e-2),
    and overdamped (q < 0) regimes with < 1e-18 mismatch at branch transitions.
    """
    w = q * (t * t)
    near_crit = w.abs() < 1e-2
    under = (~near_crit) & (w > 0.0)
    over = (~near_crit) & (w < 0.0)

    # Near-critical Taylor series in w = q * t^2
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

    # Underdamped (q > 0): omega_d = sqrt(q)
    q_pos = torch.where(under, q, torch.ones_like(q))
    wd = torch.sqrt(q_pos)
    wd_t = wd * t
    ec_under = decay_t * torch.cos(wd_t)
    ee_under = decay_t * torch.sin(wd_t) / wd

    # Overdamped (q < 0): beta = sqrt(-q) < sigma -> both exponents non-positive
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


def _f2_decay(t, w0, z, sigma, q):
    """Decaying homogeneous part f_2(t) of S_2(t) = t - 2*z/w0 + f_2(t) for t >= 0."""
    ec, ee = _exp_ce_2nd(t, sigma, q)
    return (2.0 * z / w0) * ec + (2.0 * z * z - 1.0) * ee


def _s2_primitive(t, w0, z, sigma, q):
    """Exact integrated unit-step response S_2(t; w0, zeta) = int_0^{max(t,0)} a_{step,2}(xi) dxi."""
    pos = t > 0.0
    t_pos = torch.where(pos, t, torch.zeros_like(t))
    val = t_pos - (2.0 * z / w0) + _f2_decay(t_pos, w0, z, sigma, q)
    return torch.where(pos, val, torch.zeros_like(val))


def _discrete_1st_order_tf(omega, delay, d_exp, tau_m, k_vals, k_init):
    """Exact discrete-equivalent Z-transform (re, im) for a 1st-order ZOH + exposure channel.

    Splits sum_{k=1}^inf h_d[k] exp(-j*omega*k) into exact finite lags k = 1..k_init
    plus the exact closed-form geometric series tail for k >= k_init + 1.
    """
    # Broadcast plant params against lag axis (..., K)
    t1 = k_vals - delay.unsqueeze(-1)
    t2 = t1 - d_exp.unsqueeze(-1)
    t3 = t1 - 1.0
    t4 = t2 - 1.0
    tau_u = tau_m.unsqueeze(-1)

    h_k = (
        _s1_primitive(t1, tau_u)
        - _s1_primitive(t2, tau_u)
        - _s1_primitive(t3, tau_u)
        + _s1_primitive(t4, tau_u)
    ) / d_exp.unsqueeze(-1)

    wk = omega.unsqueeze(-1) * k_vals
    re_init = (h_k * torch.cos(wk)).sum(dim=-1)
    im_init = -(h_k * torch.sin(wk)).sum(dim=-1)

    # Exact geometric tail for k >= k_init + 1:
    # h_d[k] = h_d[k_init + 1] * r^(k - (k_init + 1)), r = exp(-1 / tau_m)
    k_tail = float(k_init + 1)
    t4_tail = k_tail - d_exp - delay - 1.0  # strictly > 0 by construction of k_init
    tiny_tau = tau_m <= 1e-12
    tau_safe = torch.where(tiny_tau, torch.ones_like(tau_m), tau_m)
    ratio_tail = t4_tail / tau_safe
    zero_tail = tiny_tau | (ratio_tail > 60.0)
    tau_tail = torch.where(zero_tail, torch.ones_like(tau_m), tau_safe)

    inv_tau = 1.0 / tau_tail
    r = torch.exp(-inv_tau)
    c_r = -torch.expm1(-inv_tau)           # 1 - r, cancellation-free for huge tau_m
    c_d = -torch.expm1(-d_exp * inv_tau)   # 1 - exp(-d_exp / tau_m)
    exp_t4 = torch.exp(-torch.where(zero_tail, torch.zeros_like(t4_tail), t4_tail) * inv_tau)
    amp_tail = torch.where(
        zero_tail,
        torch.zeros_like(exp_t4),
        (tau_tail / d_exp) * c_r * c_d * exp_t4,
    )

    theta = -omega * k_tail
    cos_th = torch.cos(theta)
    sin_th = torch.sin(theta)
    sin_half = torch.sin(0.5 * omega)
    # 1 - r * exp(-j*omega) = [c_r + 2*r*sin^2(omega/2)] + j*[r*sin(omega)]
    den_re = c_r + 2.0 * r * (sin_half * sin_half)
    den_im = r * torch.sin(omega)
    den_sq = den_re * den_re + den_im * den_im

    re_tail = amp_tail * (cos_th * den_re + sin_th * den_im) / den_sq
    im_tail = amp_tail * (sin_th * den_re - cos_th * den_im) / den_sq
    return re_init + re_tail, im_init + im_tail


def _discrete_2nd_order_tf(omega, delay, d_exp, w0, z, k_vals, k_init):
    """Exact discrete-equivalent Z-transform (re, im) for a 2nd-order ZOH + exposure channel.

    Uses the exact 2nd-order characteristic recurrence of the discrete poles
    a_1 = 2*exp(-sigma)*C(1; q), a_2 = exp(-2*sigma) for the infinite tail k >= k_init + 1,
    valid uniformly across underdamped, critically damped, and overdamped regimes.
    """
    sigma = z * w0
    q = (w0 * w0) * (1.0 - z * z)

    t1 = k_vals - delay.unsqueeze(-1)
    t2 = t1 - d_exp.unsqueeze(-1)
    t3 = t1 - 1.0
    t4 = t2 - 1.0
    w0_u, z_u, sig_u, q_u = w0.unsqueeze(-1), z.unsqueeze(-1), sigma.unsqueeze(-1), q.unsqueeze(-1)

    h_k = (
        _s2_primitive(t1, w0_u, z_u, sig_u, q_u)
        - _s2_primitive(t2, w0_u, z_u, sig_u, q_u)
        - _s2_primitive(t3, w0_u, z_u, sig_u, q_u)
        + _s2_primitive(t4, w0_u, z_u, sig_u, q_u)
    ) / d_exp.unsqueeze(-1)

    wk = omega.unsqueeze(-1) * k_vals
    re_init = (h_k * torch.cos(wk)).sum(dim=-1)
    im_init = -(h_k * torch.sin(wk)).sum(dim=-1)

    # Exact closed-form 2nd-order tail for k >= k_init + 1 using homogeneous f_2(t)
    # (linear and constant terms of S_2 cancel identically because t_4 > 0)
    def _h_tail(k_scalar):
        tt1 = k_scalar - delay
        tt2 = tt1 - d_exp
        tt3 = tt1 - 1.0
        tt4 = tt2 - 1.0
        return (
            _f2_decay(tt1, w0, z, sigma, q)
            - _f2_decay(tt2, w0, z, sigma, q)
            - _f2_decay(tt3, w0, z, sigma, q)
            + _f2_decay(tt4, w0, z, sigma, q)
        ) / d_exp

    k_tail = float(k_init + 1)
    y0 = _h_tail(k_tail)
    y1 = _h_tail(k_tail + 1.0)

    one = torch.ones_like(sigma)
    ec1, _ = _exp_ce_2nd(one, sigma, q)
    a1 = 2.0 * ec1
    a2 = torch.exp(-2.0 * sigma)

    y1_prime = y1 - a1 * y0
    th1 = -omega * k_tail
    th2 = -omega * (k_tail + 1.0)
    num_re = y0 * torch.cos(th1) + y1_prime * torch.cos(th2)
    num_im = y0 * torch.sin(th1) + y1_prime * torch.sin(th2)

    # 1 - a_1 * exp(-j*omega) + a_2 * exp(-2j*omega)
    den_re = 1.0 - a1 * torch.cos(omega) + a2 * torch.cos(2.0 * omega)
    den_im = a1 * torch.sin(omega) - a2 * torch.sin(2.0 * omega)
    den_sq = den_re * den_re + den_im * den_im

    re_tail = (num_re * den_re + num_im * den_im) / den_sq
    im_tail = (num_im * den_re - num_re * den_im) / den_sq
    return re_init + re_tail, im_init + im_tail


def zoh_plant_transfer_function(
    freqs_hz,
    fs_hz,
    delay_frames,
    tau_rise_frames=0.0,
    d_exp=1.0,
    omega_0=None,
    zeta=None,
    creep_alphas=None,
    creep_taus=None,
    continuous=False,
):
    """Exact discrete-equivalent (aliased Z-transform) ZOH + DM + camera-exposure transfer function.

    By default (``continuous=False``), evaluates the exact discrete sequence-to-sequence
    frequency response :math:`G_{\\text{ZOH}}(e^{j\\omega}) = \\sum_{k=1}^{\\infty} h_d[k] e^{-j\\omega k}`
    mapping discrete DAC commands :math:`\\{u[n]\\}` held on :math:`[n + \\tau, n + 1 + \\tau)`
    through continuous DM dynamics to frame-averaged exposure outputs
    :math:`\\bar{a}[k] = \\frac{1}{d_{\\text{exp}}} \\int_{k - d_{\\text{exp}}}^{k} a_{\\text{eff}}(t)\\,dt`,
    where :math:`\\omega = 2\\pi f / f_s` (rad/frame).

    The discrete sum is evaluated in closed form by splitting the finite overlap lags
    :math:`k = 1, \\dots, K_{\\text{init}}` from the exact infinite geometric series tail
    for :math:`k > K_{\\text{init}}` across 1st-order exponential modes, 2nd-order
    (underdamped, critically damped, and overdamped) membrane resonance, and arbitrary
    additive Prony viscoelastic creep terms :math:`\\sum_p \\alpha_p / (1 + s\\tau_p/f_s)`.

    When ``continuous=True``, returns instead the unaliased continuous-time Fourier product
    :math:`G_c(j\\omega) = e^{-j\\omega\\tau} \\frac{1 - e^{-j\\omega}}{j\\omega}
    \\frac{1 - e^{-j\\omega d_{\\text{exp}}}}{j\\omega d_{\\text{exp}}} H_{\\text{DM}}(j\\omega)`.

    All working dtypes and devices are inferred dynamically from tensor inputs
    (``float32``/``complex64`` on MPS/CPU/CUDA; ``float64``/``complex128`` on CPU/CUDA
    for ``torch.autograd.gradcheck``).

    Args:
        freqs_hz (float or torch.Tensor): Temporal frequencies in Hz.
        fs_hz (float or torch.Tensor): AO loop sampling frequency in Hz (> 0).
        delay_frames (float or torch.Tensor): Pure transport/RTC delay in frames (>= 0).
        tau_rise_frames (float or torch.Tensor): 1st-order DM rise time in frames (>= 0).
            Ignored when ``omega_0`` is provided.
        d_exp (float or torch.Tensor): Exposure integration fraction in ``(0, 1]`` frames.
        omega_0 (float or torch.Tensor, optional): 2nd-order natural frequency in rad/frame (> 0).
        zeta (float or torch.Tensor, optional): 2nd-order damping ratio (> 0). Required if
            ``omega_0`` is specified.
        creep_alphas (sequence or torch.Tensor, optional): Prony creep amplitudes :math:`\\alpha_p`.
        creep_taus (sequence or torch.Tensor, optional): Prony creep time constants :math:`\\tau_p` (frames).
        continuous (bool): If ``False`` (default), return exact discrete-equivalent
            :math:`G_{\\text{ZOH}}(e^{j\\omega})`; if ``True``, return unaliased continuous :math:`G_c(j\\omega)`.

    Returns:
        torch.Tensor: Complex transfer function values matching the inferred complex dtype.
    """
    if isinstance(fs_hz, (int, float)) and fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    if isinstance(d_exp, (int, float)) and (d_exp <= 0 or d_exp > 1.0):
        raise ValueError(f"d_exp must be in (0, 1], got {d_exp}")
    if isinstance(delay_frames, (int, float)) and delay_frames < 0:
        raise ValueError(f"delay_frames must be non-negative, got {delay_frames}")
    if (omega_0 is None) != (zeta is None):
        raise ValueError("omega_0 and zeta must either both be provided or both be None.")
    if (creep_alphas is None) != (creep_taus is None):
        raise ValueError("creep_alphas and creep_taus must either both be provided or both be None.")

    dtype, device = _infer_dtype_and_device(
        freqs_hz,
        fs_hz,
        delay_frames,
        tau_rise_frames,
        d_exp,
        omega_0,
        zeta,
        creep_alphas,
        creep_taus,
    )

    freqs = _as_real_tensor(freqs_hz, dtype, device)
    fs = _as_real_tensor(fs_hz, dtype, device)
    delay = _as_real_tensor(delay_frames, dtype, device)
    d_exp_t = _as_real_tensor(d_exp, dtype, device)

    # Dimensionless angular frequency omega = 2 * pi * f / fs (rad/frame)
    omega = (2.0 * math.pi) * (freqs / fs)

    if continuous:
        # Unaliased continuous-time Fourier product G_c(j*omega)
        env = _unnormalized_sinc(0.5 * omega) * _unnormalized_sinc(0.5 * omega * d_exp_t)
        phase = -omega * (delay + 0.5 + 0.5 * d_exp_t)
        hold_re = env * torch.cos(phase)
        hold_im = env * torch.sin(phase)

        if omega_0 is None:
            tau_rise = _as_real_tensor(tau_rise_frames, dtype, device)
            wt = omega * tau_rise
            denom = 1.0 + wt * wt
            dm_re = 1.0 / denom
            dm_im = -wt / denom
        else:
            w0 = _as_real_tensor(omega_0, dtype, device)
            z = _as_real_tensor(zeta, dtype, device)
            w0_sq = w0 * w0
            a = w0_sq - omega * omega
            b = 2.0 * z * w0 * omega
            denom = a * a + b * b
            dm_re = (w0_sq * a) / denom
            dm_im = -(w0_sq * b) / denom

        if creep_alphas is not None:
            alphas = _as_real_tensor(creep_alphas, dtype, device).reshape(-1)
            taus = _as_real_tensor(creep_taus, dtype, device).reshape(-1)
            if alphas.shape != taus.shape:
                raise ValueError(
                    f"creep_alphas and creep_taus must have the same number of terms, "
                    f"got {tuple(alphas.shape)} and {tuple(taus.shape)}"
                )
            if alphas.numel() > 0:
                wp = omega.unsqueeze(-1) * taus
                denom_p = 1.0 + wp * wp
                dm_re = dm_re + (alphas / denom_p).sum(dim=-1)
                dm_im = dm_im - (alphas * wp / denom_p).sum(dim=-1)

        out_re = hold_re * dm_re - hold_im * dm_im
        out_im = hold_re * dm_im + hold_im * dm_re
        return torch.complex(out_re, out_im)

    # Exact discrete-equivalent Z-transform G_ZOH(exp(j*omega)) = sum_{k=1}^inf h_d[k] exp(-j*omega*k)
    max_delay = float(delay.detach().max().item()) if delay.numel() > 0 else 0.0
    k_init = max(math.floor(max_delay) + 3, 3)
    k_vals = torch.arange(1, k_init + 1, dtype=dtype, device=device)

    if omega_0 is None:
        tau_rise = _as_real_tensor(tau_rise_frames, dtype, device)
        out_re, out_im = _discrete_1st_order_tf(omega, delay, d_exp_t, tau_rise, k_vals, k_init)
    else:
        w0 = _as_real_tensor(omega_0, dtype, device)
        z = _as_real_tensor(zeta, dtype, device)
        out_re, out_im = _discrete_2nd_order_tf(omega, delay, d_exp_t, w0, z, k_vals, k_init)

    if creep_alphas is not None:
        alphas = _as_real_tensor(creep_alphas, dtype, device).reshape(-1)
        taus = _as_real_tensor(creep_taus, dtype, device).reshape(-1)
        if alphas.shape != taus.shape:
            raise ValueError(
                f"creep_alphas and creep_taus must have the same number of terms, "
                f"got {tuple(alphas.shape)} and {tuple(taus.shape)}"
            )
        if alphas.numel() > 0:
            # Broadcast creep mode axis P on dim -1 (and lag axis K inside _discrete_1st_order_tf)
            c_re, c_im = _discrete_1st_order_tf(
                omega.unsqueeze(-1),
                delay.unsqueeze(-1),
                d_exp_t.unsqueeze(-1),
                taus,
                k_vals,
                k_init,
            )
            out_re = out_re + (alphas * c_re).sum(dim=-1)
            out_im = out_im + (alphas * c_im).sum(dim=-1)

    return torch.complex(out_re, out_im)


def closedLoopTransferFunction(freq, ao_freq, ki, leak, nb_frame_delay):
    """
    Return the temporal closed loop transfer function 1 / (1 + H_ol).
    Same arguments as openLoopTransferFunction. Source: AOPERA (R. Fetick)

    Computed as controller_den / (controller_den + plant) (see
    _LoopPolynomials), which equals 1 / (1 + H_ol) but stays finite at the
    pole of a leak-free integrator: there it gives exactly 0, the limit of
    1 / (1 + H_ol) as H_ol -> infinity.
    """
    controller_den, plant = _LoopPolynomials(freq, ao_freq, ki, leak, nb_frame_delay)
    return controller_den / (controller_den + plant)


def noiseTransferFunction(freq, ao_freq, ki, leak, nb_frame_delay):
    """
    Return the noise transfer function H_ol / (1 + H_ol) = 1 - CLTF.
    Same arguments as openLoopTransferFunction.
    Source: AOPERA (R. Fetick), control.noise_transfer

    Computed as plant / (controller_den + plant) (see _LoopPolynomials), so
    it is exactly 1 at the pole of a leak-free integrator instead of NaN.
    """
    controller_den, plant = _LoopPolynomials(freq, ao_freq, ki, leak, nb_frame_delay)
    return plant / (controller_den + plant)


def NoiseTransferGain(ao_freq, ki, leak, nb_frame_delay, n_freq=1024):
    """
    Noise propagation gain of the loop, ``(2 / F) * integral_0^{F/2} |NTF(nu)|^2 dnu``:
    the factor by which white measurement noise reaches the residual. Source:
    AOPERA simulation (2-D mode, `ntf_integral`).

    Args:
        ao_freq (float): Loop frequency F (Hz).
        ki, leak (torch array): Integrator gain and leak, shape (B,) (or scalars).
        nb_frame_delay (float): Loop delay in frames (see openLoopTransferFunction).

    Returns:
        torch array: shape (B,) (or (1,) for scalar ki and leak).
    """
    dtype, device = _infer_dtype_and_device(ao_freq, ki, leak, nb_frame_delay)
    ki = _as_real_tensor(ki, dtype, device)
    leak = _as_real_tensor(leak, dtype, device)
    if isinstance(ao_freq, torch.Tensor):
        ao_freq_t = _as_real_tensor(ao_freq, dtype, device)
        nu = torch.linspace(0.0, 0.5, n_freq, dtype=dtype, device=device) * ao_freq_t
    else:
        nu = torch.linspace(0.0, float(ao_freq) / 2.0, n_freq, dtype=dtype, device=device)
    # The +1e-7 Hz offset predates the pole-free noiseTransferFunction (which is
    # finite at nu = 0 even for leak = 1); it is kept so the gain is unchanged.
    ntf = noiseTransferFunction(nu + 1e-7, ao_freq, ki.unsqueeze(-1), leak.unsqueeze(-1), nb_frame_delay)
    return torch.trapezoid(ntf.abs() ** 2, nu, dim=-1) * 2 / ao_freq


def TemporalFrequency(fx, fy, windSpeedVector_x, windSpeedVector_y):
    """Temporal frequency (Hz) f . v that frozen flow at wind (vx, vy) maps
    spatial frequency (fx, fy) to. Offset slightly from 0 to avoid the
    integrator pole."""
    fx_temporal = fx * windSpeedVector_x + 1e-7
    fy_temporal = fy * windSpeedVector_y + 1e-7
    return fx_temporal + fy_temporal


def GetTemporalErrorPSD(
    fx, fy, freq, ki, leak, delayFrames, windSpeedVector_x, windSpeedVector_y
):
    """
    Computes the temporal error power spectral density (PSD) given the spatial frequencies and other parameters.

    Args:
        fx (torch array): Spatial frequency components in the x direction
        fy (torch array): Spatial frequency components in the y direction
        freq (float): Temporal frequency of the system
        ki, leak: Integrator gain and leak
        delayFrames (int): Number of frames for delay
        windSpeedVector_x, windSpeedVector_y (torch array): Wind speed vector [vx, vy]

    Returns:
        torch array: ``|CLTF(f . v)|^2``, the servo-lag rejection of each frequency
    """
    f_temporal = TemporalFrequency(fx, fy, windSpeedVector_x, windSpeedVector_y)

    ETF = closedLoopTransferFunction(f_temporal, freq, ki, leak, delayFrames)
    ETF = torch.abs(ETF) ** 2

    return ETF


def GetTemporalNoisePSD(
    fx, fy, freq, ki, leak, delayFrames, windSpeedVector_x, windSpeedVector_y
):
    """``|NTF(f . v)|^2`` under frozen flow, the temporal filter AOPERA applies to
    the aliasing PSD (2-D mode). Same arguments as GetTemporalErrorPSD."""
    f_temporal = TemporalFrequency(fx, fy, windSpeedVector_x, windSpeedVector_y)
    return torch.abs(noiseTransferFunction(f_temporal, freq, ki, leak, delayFrames)) ** 2


# ---------------------------------------------------------------------------
# WFS noise
# ---------------------------------------------------------------------------

def WFSNoiseVariance(nphotons, ron, n_valid_pixels, photon_factor, ron_factor):
    """
    Phase measurement-noise variance per WFS pixel (rad^2, at the sensing
    wavelength): s_ph / n + s_ron (RON / n)^2 with n = nphotons / n_valid_pixels
    photons per illuminated pixel. The constants s_ph, s_ron carry the WFS
    sensitivity; AOPERA's PWFS uses s_ph = (1 + emccd) / nfaces and s_ron = 1
    (ffwfs.PWFS.var_photon_subap / var_ron_subap).
    """
    n = nphotons / n_valid_pixels
    return photon_factor / n + ron_factor * (ron / n) ** 2


def GetNoisePSD(corrected, noise_gain, variance_rad, sensing_wavelength, pitch):
    """
    White WFS-noise OPD PSD (m^2 m^2) propagated through the loop:
    corrected * G_n * variance * (lambda_wfs / 2 pi)^2 * pitch^2. Per-pixel
    variance sigma^2 sampled at pitch d is white with PSD sigma^2 d^2 over
    ``|f| < 1/(2d)``; only the corrected band (`corrected`, c * LP) reaches the DM.
    Source: AOPERA aopsd.psd_noise (2-D mode).

    Args:
        corrected (torch array): c * LP mask, (B, N, N).
        noise_gain (torch array): NoiseTransferGain, broadcastable to (B, 1, 1).
        variance_rad (torch array): WFSNoiseVariance, broadcastable to (B, 1, 1).
        sensing_wavelength (float): WFS wavelength (m), converts rad to OPD.
        pitch (float): WFS measurement pitch in the pupil (m).
    """
    variance_opd = variance_rad * (sensing_wavelength / (2 * torch.pi)) ** 2
    return corrected * noise_gain * variance_opd * pitch**2


# ---------------------------------------------------------------------------
# PSD -> covariance / screens / OTF pieces
# ---------------------------------------------------------------------------

def PSDToCovariance(psd, dF):
    """
    Autocovariance B(rho) = dF^2 Re FFT2[ifftshift PSD](rho) of a centered
    (fftshift-convention) PSD. Zero lag lands at index [0, 0] (unshifted).
    An OPD PSD gives an OPD covariance in m^2. Source: AOPERA otfpsf.psd2otf,
    maoppy ParametricPSFfromPSD._otfTurbulent.
    """
    shifted = torch.fft.ifftshift(psd, dim=(-2, -1))
    return torch.fft.fft2(shifted, dim=(-2, -1)).real * dF**2


def _SafeSqrt(x):
    """sqrt with a zero (not infinite) gradient at x = 0."""
    positive = x > 0
    safe = torch.where(positive, x, torch.ones_like(x))
    return torch.where(positive, torch.sqrt(safe), torch.zeros_like(x))


def PSDToScreen(psd, dF, noise=None):
    """
    One random screen with covariance PSDToCovariance(psd, dF), periodic over
    the grid. Same normalization as PhaseDataset's generator (physical PSD times
    dF^2 N^2, complex white noise times sqrt(2), ortho FFT, real part), so an
    OPD PSD gives an OPD screen in m. Differentiable w.r.t. psd
    (reparameterization); pass `noise` (complex, same shape) to fix the draw.
    """
    N = psd.shape[-1]
    if noise is None:
        noise = torch.randn(psd.shape, dtype=_complex_dtype(psd.dtype), device=psd.device)
    amplitude = _SafeSqrt(torch.fft.ifftshift(psd, dim=(-2, -1)) * dF**2 * N**2)
    return torch.fft.fft2(amplitude * noise * math.sqrt(2), dim=(-2, -1), norm="ortho").real


def JitterOTF(rho_x, rho_y, sigma, angle, wavelength):
    """
    Gaussian tip-tilt jitter OTF exp(-2 pi^2 (s1^2 r1^2 + s2^2 r2^2) / lambda^2),
    where (r1, r2) is the lag (rho_x, rho_y) rotated by `angle`.

    Args:
        rho_x, rho_y (torch array): Pupil-plane lag (m), (N, N).
        sigma (torch array): Jitter rms along the two principal axes (rad), (B, 2).
        angle (torch array): Rotation of the principal axes (rad), (B,).
        wavelength (float): Imaging wavelength (m).
    """
    cos = torch.cos(angle).view(-1, 1, 1)
    sin = torch.sin(angle).view(-1, 1, 1)
    r1 = rho_x * cos + rho_y * sin
    r2 = -rho_x * sin + rho_y * cos
    s1 = sigma[:, 0].view(-1, 1, 1)
    s2 = sigma[:, 1].view(-1, 1, 1)
    return torch.exp(-2 * torch.pi**2 * ((s1 * r1) ** 2 + (s2 * r2) ** 2) / wavelength**2)


# ---------------------------------------------------------------------------
# Random AO conditions
# ---------------------------------------------------------------------------

def DrawAOParameters(Nphases, nLayersRange, r0Range, L0Range, levelOfCorrectionRange,
                     loopGainRange, loopLeakRange, photonRange, RONRange, windSpeedRange,
                     height_exp_dist_lambda, device):
    """
    Draws one batch of random atmosphere/loop/detector conditions from the
    global torch RNG. Shared by PhaseDataset and PSFDataset, so for a given seed
    both draw identical conditions.

    Returns a dict of canonical shapes (B = Nphases, L = number of layers):
        r0, L0, level_of_correction, loop_gain, loop_leak, nphotons, ron: (B,)
        fractional_r0, layer_heights, wind_speed: (L, B)
        wind: (2, L, B), component 0 along array dim -2 (fx)
    """
    nLayers = int(torch.randint(*nLayersRange, (1,)))
    r0 = torch.empty(Nphases, device=device).uniform_(*r0Range)
    L0 = torch.empty(Nphases, device=device).uniform_(*L0Range)

    levelOfCorrection = torch.empty(Nphases, device=device).uniform_(*levelOfCorrectionRange)
    loopGain = torch.empty(Nphases, device=device).uniform_(*loopGainRange)
    loopLeak = torch.empty(Nphases, device=device).uniform_(*loopLeakRange)

    Nphotons = torch.pow(10, torch.empty(Nphases, device=device).uniform_(*photonRange))
    RON = torch.empty(Nphases, device=device).uniform_(*RONRange)

    fractionalr0 = torch.empty(nLayers, Nphases, device=device).uniform_(0., 1.)
    random_to_sort = torch.empty(nLayers, Nphases, device=device).uniform_(0., 0.5)
    _, index_sorted = torch.sort(fractionalr0 + random_to_sort, dim=0)
    fractionalr0 = torch.gather(fractionalr0, dim=0, index=index_sorted)
    fractionalr0 = fractionalr0 / torch.sum(fractionalr0, dim=0)

    layerHeights = torch.empty(nLayers, Nphases, device=device).exponential_(lambd=height_exp_dist_lambda)
    layerHeights, _ = torch.sort(layerHeights, dim=0, descending=True)

    windSpeed = torch.empty(nLayers, Nphases, device=device).uniform_(*windSpeedRange)
    windDirection = torch.empty(nLayers, Nphases, device=device).uniform_(0, 2*torch.pi)
    
    # currentIntegratedWindSpeed = torch.sum(
    #     fractionalr0 * torch.abs(windSpeed) ** (5 / 3), dim=0
    # ) ** (3 / 5)

    windSpeedVector_x = windSpeed * torch.cos(windDirection)
    windSpeedVector_y = windSpeed * torch.sin(windDirection)

    return {
        "r0": r0,
        "L0": L0,
        "level_of_correction": levelOfCorrection,
        "loop_gain": loopGain,
        "loop_leak": loopLeak,
        "nphotons": Nphotons,
        "ron": RON,
        "fractional_r0": fractionalr0,
        "layer_heights": layerHeights,
        "wind_speed": windSpeed,
        "wind": torch.stack((windSpeedVector_x, windSpeedVector_y)),
    }
