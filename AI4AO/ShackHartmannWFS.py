from collections import OrderedDict
import math

import numpy as np
import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]

from .TorchPropagator import WFS
from .Utils import CenterCrop, MakePupil

_RAD2ARCSEC = 180.0 * 3600.0 / math.pi
_MAX_MFT_WORKSPACE_BYTES = 256 * 1024 * 1024


def _parse_positive_scale(value, name, device=None):
    """Validate a positive finite real scalar (Python number or scalar tensor),
    preserving tensor dtype and ``requires_grad`` when ``value`` requires grad."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive real number, got {value!r}")
    if torch.is_tensor(value):
        if value.dtype == torch.bool or torch.is_complex(value):
            raise ValueError(f"{name} must be real and positive, got {value.dtype} tensor")
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        val_scalar = float(value.detach().item())
        if not math.isfinite(val_scalar) or val_scalar <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {val_scalar}")
        if value.requires_grad:
            out = value.reshape(())
            if device is not None and out.device != torch.device(device):
                out = out.to(device=device)
            return out
        return val_scalar
    if isinstance(value, complex):
        raise ValueError(f"{name} must be real and positive, got {value!r}")
    val_scalar = float(value)
    if not math.isfinite(val_scalar) or val_scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {val_scalar}")
    return val_scalar


def _noll_to_nm(j):
    """Return Zernike radial order ``n`` and signed azimuthal order ``m`` for Noll index ``j >= 1``."""
    n = int((-1.0 + math.sqrt(8 * (j - 1) + 1)) / 2.0)
    p = j - (n * (n + 1)) // 2
    k = n % 2
    m = ((p + k) // 2) * 2 - k
    if m != 0 and (j % 2 != 0):
        m = -m
    return n, m


def _zernike_radial(n, m_abs, r):
    """Evaluate radial Zernike polynomial ``R_n^{|m|}(r)``."""
    R = torch.zeros_like(r)
    for s in range((n - m_abs) // 2 + 1):
        coeff = (
            ((-1) ** s)
            * math.factorial(n - s)
            / (
                math.factorial(s)
                * math.factorial((n + m_abs) // 2 - s)
                * math.factorial((n - m_abs) // 2 - s)
            )
        )
        R = R + coeff * r.pow(n - 2 * s)
    return R


def _build_subap_zernike_basis(n_sub_px, n_modes, device):
    """Build local subaperture Zernike basis ``(n_modes, n_sub_px, n_sub_px)``
    for Noll indices ``j = 4, ..., 3 + n_modes`` (excluding piston/tip/tilt),
    projected orthogonal to ``(1, x, y)`` and normalized to unit RMS."""
    if n_modes == 0:
        return torch.zeros((0, n_sub_px, n_sub_px), device=device, dtype=torch.float32)

    coords = torch.linspace(-1.0, 1.0, n_sub_px, dtype=torch.float64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(xx.pow(2) + yy.pow(2))
    r_max = float(r.max().item())
    r_norm = r / r_max if r_max > 0.0 else r
    theta = torch.atan2(yy, xx)
    xx_norm2 = float(xx.pow(2).sum().item())

    modes = []
    for k in range(n_modes):
        j = 4 + k
        n, m = _noll_to_nm(j)
        R = _zernike_radial(n, abs(m), r_norm)
        if m > 0:
            z = R * torch.cos(m * theta)
        elif m < 0:
            z = R * torch.sin(abs(m) * theta)
        else:
            z = R

        # Project out piston (1) and linear tip/tilt (xx, yy) on the square patch.
        z = z - z.mean()
        if xx_norm2 > 0.0:
            z = z - ((z * xx).sum() / xx_norm2) * xx
            z = z - ((z * yy).sum() / xx_norm2) * yy

        rms = z.pow(2).mean().sqrt()
        if float(rms.item()) > 1e-12:
            z = z / rms
        modes.append(z)

    return torch.stack(modes, dim=0).to(device=device, dtype=torch.float32)


class ShackHartmannWFS(WFS):
    """
    End-to-end differentiable, frame-based Shack-Hartmann wavefront sensor.

    Follows AI4AO's pure frame-based ``WFS`` contract: ``forward(opd, pupil)``
    and ``Propagator(opd, pupil)`` always return flux-normalized 2D detector
    spot-array frames of shape ``(B, Ndet, Ndet)`` (``Ndet = Npix // detectorBinning``,
    or ``(B, Nwave, Ndet, Ndet)`` when ``collapse_wvl=False``), propagating all
    batch elements, scene sources (``AddCompanions``), wavelengths, and
    ``nSubap x nSubap`` lenslets via an exact 4-GEMM Nyquist Matrix Fourier
    Transform (``(n_eff, 2 * n_eff)``) with closed-form real Dirichlet detector
    pixel integration (``torch.sinc``), straight-through non-negative flooring,
    8-connected mask-edge linear OPD extrapolation, automatic per-subaperture
    wide-FoV upsampling, and workspace-bounded subaperture tile chunking.

    Subaperture angular scale on the detector is configured via one of five
    mutually exclusive specifications in ``WFSParams``:

    - ``sampling``: pixels per ``lambda_c / d_sub`` (``d_sub = D / nSubap``),
    - ``subapFoV``: dimensionless subaperture field of view in ``lambda_c / d_sub``,
    - ``pixelScale``: fixed sky plate scale in ``arcsec / px``,
    - ``subapFoV_arcsec``: fixed sky subaperture field of view in ``arcsec``,
    - ``f_lenslet`` and ``pixelSize``: physical focal length and pixel pitch in ``m``.

    Examples
    --------
    >>> import torch
    >>> from AI4AO import ShackHartmannWFS
    >>> params = {
    ...     "Nres": 16, "D": 1.0, "Wavelength": 635e-9,
    ...     "nSubap": 4, "nPixPerSubap": 6, "sampling": 2.0,
    ...     "centralObstruction": 0.0, "useNoise": False,
    ... }
    >>> wfs = ShackHartmannWFS(params, "cpu").eval()
    >>> with torch.no_grad():
    ...     frame = wfs(torch.zeros(2, 16, 16))
    >>> frame.shape
    torch.Size([2, 24, 24])
    """

    pupil_plane_grid = False

    def _InitFrameSize(self, ParamsDict):
        """Resolve Shack-Hartmann's unbinned square detector grid ``Npix``
        prior to ``WFS.__init__`` ``detectorBinning`` validation."""
        n_subap = int(ParamsDict["nSubap"])
        n_pix_per_subap = int(ParamsDict["nPixPerSubap"])
        n_pix = int(ParamsDict.get("Npix", n_subap * n_pix_per_subap))
        if n_pix <= 0:
            raise ValueError(f"Npix must be positive, got {n_pix}")
        self.Npix = n_pix
        return n_pix

    def __init__(self, ParamsDict, device, misreg=None, per_subap_calibration=False):
        """
        Parameters
        ----------
        ParamsDict : dict
            Instrument ``WFSParams`` dictionary. Required keys: ``Nres`` (pupil
            grid pixels), ``D`` (telescope diameter, m), ``Wavelength`` (scalar
            or 1-D sensing wavelengths, m), ``nSubap`` (lenslets per side),
            ``nPixPerSubap`` (detector pixels per lenslet side), ``useNoise``
            (bool), and exactly one angular scale specification: ``sampling``
            (pixels per ``lambda_c / d_sub``), ``subapFoV`` (``lambda_c / d_sub``),
            ``pixelScale`` (``arcsec / px``), ``subapFoV_arcsec`` (``arcsec``),
            or both ``f_lenslet`` (m) and ``pixelSize`` (m). Optional keys:
            ``centralObstruction`` (default ``0.0``), ``Npix`` (default
            ``nSubap * nPixPerSubap``), ``detectorBinning`` (positive integer
            dividing ``Npix``, default ``1``), ``spotCrosstalk`` (default ``False``),
            ``lightThreshold`` (default ``0.5``), ``validSubaps`` (boolean
            mask of shape ``(nSubap, nSubap)``), ``centroidThreshold``
            (default ``None``), ``centroidSoftness`` (default ``50.0``),
            ``centroidWindow`` (default ``None``), ``FlipLeftRight`` (default
            ``False``), ``FlipTopBottom`` (default ``False``), ``nSubapModes``
            (default ``3``: defocus and astigmatisms), and
            ``wavelengthWeights`` (optional 1-D non-negative spectral weights
            matching ``Wavelength``).
        device : str or torch.device
            Device on which module buffers and parameters live.
        misreg : dict, optional
            Initial MLA-to-detector geometric misregistration dict with keys
            ``rotationAngle`` (deg), ``shiftX`` (detector px), ``shiftY``
            (detector px), ``anamorphosisAngle`` (deg), ``radialScaling`` (%),
            and ``tangentialScaling`` (%).
        per_subap_calibration : bool, default False
            When ``False``, subaperture Zernike aberrations are tied globally
            across all lenslets via a differentiable mean; when ``True``, each
            lenslet's aberrations vary independently.
        """
        n_res = int(ParamsDict["Nres"])
        d_tel = float(ParamsDict["D"])
        n_subap = int(ParamsDict["nSubap"])
        n_pix_per_subap = int(ParamsDict["nPixPerSubap"])
        if n_res <= 0:
            raise ValueError(f"Nres must be positive, got {n_res}")
        if d_tel <= 0:
            raise ValueError(f"D must be positive, got {d_tel}")
        if n_subap <= 0:
            raise ValueError(f"nSubap must be positive, got {n_subap}")
        if n_pix_per_subap <= 0:
            raise ValueError(f"nPixPerSubap must be positive, got {n_pix_per_subap}")

        d_sub = d_tel / n_subap
        raw_sampling = ParamsDict.get("sampling", None)
        raw_subap_fov = ParamsDict.get("subapFoV", None)
        raw_pixel_scale = ParamsDict.get("pixelScale", None)
        raw_subap_fov_arcsec = ParamsDict.get("subapFoV_arcsec", None)
        raw_f_lenslet = ParamsDict.get("f_lenslet", None)
        raw_pixel_size = ParamsDict.get("pixelSize", None)

        if (raw_f_lenslet is not None) != (raw_pixel_size is not None):
            raise ValueError(
                "Both 'f_lenslet' and 'pixelSize' must be provided together."
            )

        provided_scales = []
        if raw_sampling is not None:
            provided_scales.append("sampling")
        if raw_subap_fov is not None:
            provided_scales.append("subapFoV")
        if raw_pixel_scale is not None:
            provided_scales.append("pixelScale")
        if raw_subap_fov_arcsec is not None:
            provided_scales.append("subapFoV_arcsec")
        if raw_f_lenslet is not None:
            provided_scales.append("f_lenslet/pixelSize")

        if len(provided_scales) == 0:
            raise ValueError(
                "WFSParams must specify one of 'sampling', 'subapFoV', "
                "'pixelScale', 'subapFoV_arcsec', or both 'f_lenslet' and 'pixelSize'."
            )
        if len(provided_scales) > 1:
            raise ValueError(
                "WFSParams angular scale keys are mutually exclusive; got "
                f"{', '.join(provided_scales)}."
            )

        wl_init = torch.as_tensor(ParamsDict["Wavelength"], dtype=torch.float64)
        if (
            torch.is_complex(wl_init)
            or wl_init.dim() > 1
            or not torch.isfinite(wl_init).all()
            or not torch.all(wl_init > 0)
        ):
            raise ValueError("Wavelength must be a positive real scalar or 1-D sequence.")
        wl_init = wl_init.reshape(-1)
        lambda_c = float(0.5 * (wl_init.min() + wl_init.max()).item())

        f_lenslet = None
        pixel_size = None
        pixel_scale_rad = None
        if raw_sampling is not None:
            sampling = _parse_positive_scale(raw_sampling, "sampling", device=device)
        elif raw_subap_fov is not None:
            subap_fov = _parse_positive_scale(raw_subap_fov, "subapFoV", device=device)
            sampling = float(n_pix_per_subap) / subap_fov
        elif raw_pixel_scale is not None:
            ps_arcsec = _parse_positive_scale(raw_pixel_scale, "pixelScale", device=device)
            pixel_scale_rad = ps_arcsec / _RAD2ARCSEC
            sampling = (lambda_c / d_sub) / pixel_scale_rad
        elif raw_subap_fov_arcsec is not None:
            fov_arcsec = _parse_positive_scale(
                raw_subap_fov_arcsec, "subapFoV_arcsec", device=device
            )
            pixel_scale_rad = (fov_arcsec / float(n_pix_per_subap)) / _RAD2ARCSEC
            sampling = (lambda_c / d_sub) / pixel_scale_rad
        else:
            f_lenslet = _parse_positive_scale(raw_f_lenslet, "f_lenslet", device=device)
            pixel_size = _parse_positive_scale(raw_pixel_size, "pixelSize", device=device)
            pixel_scale_rad = pixel_size / f_lenslet
            sampling = (lambda_c / d_sub) / pixel_scale_rad

        n_mla = n_subap * n_pix_per_subap
        n_pix = int(ParamsDict.get("Npix", n_mla))
        if n_pix <= 0:
            raise ValueError(f"Npix must be positive, got {n_pix}")

        light_threshold = float(ParamsDict.get("lightThreshold", 0.5))
        if not (0.0 <= light_threshold <= 1.0):
            raise ValueError(f"lightThreshold must be in [0, 1], got {light_threshold}")

        centroid_threshold = ParamsDict.get("centroidThreshold", None)
        if centroid_threshold is not None:
            centroid_threshold = float(centroid_threshold)
            if centroid_threshold < 0.0:
                raise ValueError(
                    f"centroidThreshold must be non-negative, got {centroid_threshold}"
                )

        centroid_softness = float(ParamsDict.get("centroidSoftness", 50.0))
        if centroid_softness <= 0.0:
            raise ValueError(
                f"centroidSoftness must be positive, got {centroid_softness}"
            )

        centroid_window = ParamsDict.get("centroidWindow", None)
        if centroid_window is not None:
            centroid_window = float(centroid_window)
            if centroid_window <= 0.0:
                raise ValueError(
                    f"centroidWindow must be positive, got {centroid_window}"
                )

        n_subap_modes = int(ParamsDict.get("nSubapModes", 3))
        if n_subap_modes < 0:
            raise ValueError(
                f"nSubapModes must be non-negative, got {n_subap_modes}"
            )
        if "mftOversample" in ParamsDict:
            raise ValueError(
                "WFSParams key 'mftOversample' has been removed; ShackHartmannWFS "
                "uses exact parameter-free Dirichlet MFT pixel integration."
            )

        # Pass a minimal safe base dict to WFS.__init__ (avoiding unused large
        # Nres * sampling mask grids and missing 'sampling' keys).
        base_params = dict(ParamsDict)
        base_params["sampling"] = 1.0
        base_params.setdefault("centralObstruction", 0.0)
        base_params.setdefault("useNoise", False)

        super().__init__(base_params, device)

        self.initialized = False
        self.nSubap = n_subap
        self.nPixPerSubap = n_pix_per_subap
        self.N_mla = n_mla
        self.Npix = n_pix
        self.d_sub = d_sub
        self.f_lenslet = f_lenslet
        self.pixelSize = pixel_size
        self._pixel_scale_rad = pixel_scale_rad
        self.sampling = sampling
        self.spotCrosstalk = bool(ParamsDict.get("spotCrosstalk", False))
        self.lightThreshold = light_threshold
        self.centroidThreshold = centroid_threshold
        self.centroidSoftness = centroid_softness
        self.centroidWindow = centroid_window
        self.nSubapModes = n_subap_modes
        self._flip_lr = bool(ParamsDict.get("FlipLeftRight", False))
        self._flip_tb = bool(ParamsDict.get("FlipTopBottom", False))
        self._per_subap_calibration = bool(per_subap_calibration)
        self._max_mft_workspace_bytes = _MAX_MFT_WORKSPACE_BYTES

        # Bounded LRU caches for Nyquist MFT, Dirichlet integration, and upsampling matrices.
        self._nyquist_mft_cache = OrderedDict()
        self._mft_kernel_cache = OrderedDict()
        self._upsample_matrix_cache = OrderedDict()

        # Optional per-wavelength spectral flux weights (non-persistent buffer).
        self.register_buffer("_wavelength_weights", None, persistent=False)
        raw_wl_weights = ParamsDict.get("wavelengthWeights", None)
        if raw_wl_weights is not None:
            self._buffers["_wavelength_weights"] = self._validate_wavelength_weights(
                raw_wl_weights
            )

        self.n_sub_px = math.ceil(self.Nres / self.nSubap)
        self.N_eff = self.nSubap * self.n_sub_px

        self.pupil_centers = np.array(
            [[self.Npix // 2, self.Npix // 2]], dtype=np.int32
        )
        self.extract_crop_base = (
            self.N_mla // self.detector_binning
            if self.N_mla % self.detector_binning == 0
            else self.N_mla / self.detector_binning
        )

        # Unit-scaled learnable MLA-to-detector geometric misregistration
        # parameters (mirroring DeformableMirror's O(1) parameterization).
        self._rotationAngle = nn.Parameter(
            torch.zeros(1, device=self.device, dtype=torch.float32)
        )
        self._grid_shift = nn.Parameter(
            torch.zeros(2, device=self.device, dtype=torch.float32)
        )
        self._radialScaling = nn.Parameter(
            torch.zeros(1, device=self.device, dtype=torch.float32)
        )
        self._tangentialScaling = nn.Parameter(
            torch.zeros(1, device=self.device, dtype=torch.float32)
        )
        self._anamorphosisAngle = nn.Parameter(
            torch.zeros(1, device=self.device, dtype=torch.float32)
        )

        # Learnable local subaperture Zernike aberrations (Noll j >= 4), scaled
        # by 1e-7 (100 nm per unit raw value).
        self._subapAberrations = nn.Parameter(
            torch.zeros(
                self.nSubap * self.nSubap,
                self.nSubapModes,
                device=self.device,
                dtype=torch.float32,
            )
        )
        subap_basis = _build_subap_zernike_basis(
            self.n_sub_px, self.nSubapModes, self.device
        )
        self.register_buffer("subap_zernike_basis", subap_basis, persistent=False)

        # Derived subaperture pixel-center coordinates in [-(P-1)/2, +(P-1)/2].
        box_coords = (
            torch.arange(self.nPixPerSubap, device=self.device, dtype=torch.float32)
            - (self.nPixPerSubap - 1) / 2.0
        )
        self.register_buffer("_subap_box_coords", box_coords, persistent=False)

        # Detector pixel coordinates centered on the nominal MLA array center
        # (consistent with CenterCrop(Npix, N_mla) for any parity).
        center_det = (self.Npix // 2 - self.N_mla // 2) + (self.N_mla - 1) / 2.0
        det_1d = (
            torch.arange(self.Npix, device=self.device, dtype=torch.float32)
            - center_det
        )
        det_y, det_x = torch.meshgrid(det_1d, det_1d, indexing="ij")
        self.register_buffer("_det_x", det_x, persistent=False)
        self.register_buffer("_det_y", det_y, persistent=False)

        # Valid subaperture boolean mask (nSubap, nSubap).
        valid_subaps_cfg = ParamsDict.get("validSubaps", None)
        self._explicit_valid_subaps = valid_subaps_cfg is not None
        if valid_subaps_cfg is not None:
            valid_subaps = torch.as_tensor(
                valid_subaps_cfg, device=self.device, dtype=torch.bool
            )
            if valid_subaps.shape != (self.nSubap, self.nSubap):
                raise ValueError(
                    f"validSubaps must have shape ({self.nSubap}, {self.nSubap}), "
                    f"got {tuple(valid_subaps.shape)}"
                )
        else:
            valid_subaps = self._compute_valid_subaps()
        self.register_buffer("valid_subaps", valid_subaps)

        if misreg is not None:
            self.ApplyMisreg(misreg)

        self.BuildMask()
        self.initialized = True

    def _default_float_dtype(self):
        """Return the module's current floating dtype (tracks ``.double()``)."""
        if "_wavelength" in self._buffers and self._buffers["_wavelength"] is not None:
            wl = self._buffers["_wavelength"]
            if wl.is_floating_point():
                return wl.dtype
        if "_subap_box_coords" in self._buffers and self._buffers["_subap_box_coords"] is not None:
            return self._buffers["_subap_box_coords"].dtype
        return torch.float32

    def _current_device(self):
        """Return the device on which registered module buffers currently live."""
        if "_wavelength" in self._buffers and self._buffers["_wavelength"] is not None:
            return self._buffers["_wavelength"].device
        return torch.device(self.device)

    @property
    def nValidSubap(self):
        """Number of valid illuminated subapertures."""
        return int(self.valid_subaps.sum().item())

    def _validate_wavelength_weights(self, weights, n_wave=None):
        """Validate optional 1-D real, finite, non-negative spectral weights."""
        if weights is None:
            return None
        if n_wave is None:
            n_wave = int(self._wavelength.numel())
        if torch.is_tensor(weights):
            if torch.is_complex(weights):
                raise ValueError("wavelengthWeights must be real-valued, got complex tensor")
            target_device = self._current_device()
            if weights.is_floating_point():
                w = weights.to(device=target_device)
            else:
                w = weights.to(device=target_device, dtype=self._default_float_dtype())
        else:
            if np.iscomplexobj(np.asarray(weights)):
                raise ValueError("wavelengthWeights must be real-valued, got complex array")
            w = torch.as_tensor(
                weights, device=self._current_device(), dtype=self._default_float_dtype()
            )
        if w.dim() != 1 or w.shape[0] != n_wave:
            raise ValueError(
                f"wavelengthWeights must be a 1-D sequence of length {n_wave}, "
                f"got shape {tuple(w.shape)}"
            )
        if not torch.isfinite(w).all():
            raise ValueError("wavelengthWeights must contain only finite values")
        if torch.any(w < 0):
            raise ValueError("wavelengthWeights must be non-negative")
        if not torch.any(w > 0):
            raise ValueError("wavelengthWeights must have strictly positive total weight")
        return w

    def _clear_mft_cache(self):
        if hasattr(self, "_mft_kernel_cache"):
            self._mft_kernel_cache.clear()
        if hasattr(self, "_nyquist_mft_cache"):
            self._nyquist_mft_cache.clear()
        if hasattr(self, "_upsample_matrix_cache"):
            self._upsample_matrix_cache.clear()

    def _sync_sampling_from_pixel_scale(self, wl_tensor):
        """Recompute ``self.sampling`` from fixed sky ``self._pixel_scale_rad``
        whenever wavelength changes."""
        ps_rad = getattr(self, "_pixel_scale_rad", None)
        if ps_rad is None or not hasattr(self, "d_sub"):
            return
        lambda_c = 0.5 * (wl_tensor.min() + wl_tensor.max())
        s_val = (lambda_c / float(self.d_sub)) / ps_rad
        if torch.is_tensor(s_val) and not s_val.requires_grad:
            self.sampling = float(s_val.detach().item())
        else:
            self.sampling = s_val

    def _parse_wavelength_tensor(self, value):
        target_device = self._current_device()
        if torch.is_tensor(value):
            if torch.is_complex(value):
                raise ValueError("wavelength must be real and positive")
            if value.is_floating_point():
                t = value.to(device=target_device)
            else:
                t = value.to(device=target_device, dtype=self._default_float_dtype())
        else:
            if np.iscomplexobj(np.asarray(value)):
                raise ValueError("wavelength must be real and positive")
            t = torch.as_tensor(
                value, device=target_device, dtype=self._default_float_dtype()
            )
        if t.dim() > 1:
            raise ValueError(
                "wavelength must be scalar (0-d) or a 1-D tensor of wavelengths"
            )
        if not torch.isfinite(t).all() or not torch.all(t > 0):
            raise ValueError("wavelength must be real and positive")
        return t.reshape(-1)

    @property
    def wavelength(self):
        return self._wavelength

    @wavelength.setter
    def wavelength(self, value):
        """Scalar sensing wavelength (m) or 1-D tensor of wavelengths, preserving
        floating precision (e.g. ``float64``) and autograd graphs."""
        t = self._parse_wavelength_tensor(value)
        if "_wavelength" in self._buffers:
            self._buffers["_wavelength"] = t
        else:
            self.register_buffer("_wavelength", t, persistent=False)

        self._sync_sampling_from_pixel_scale(t)
        self._clear_mft_cache()
        if (
            "_wavelength_weights" in self._buffers
            and self._buffers["_wavelength_weights"] is not None
            and self._buffers["_wavelength_weights"].numel() != t.numel()
        ):
            self._buffers["_wavelength_weights"] = None

        if getattr(self, "initialized", False):
            self.RebuildMaskAndReference()

    @property
    def wavelength_weights(self):
        """Optional 1-D per-wavelength spectral flux weights, or ``None`` for equal weights."""
        return self._wavelength_weights

    @wavelength_weights.setter
    def wavelength_weights(self, value):
        w = self._validate_wavelength_weights(value)
        if "_wavelength_weights" in self._buffers:
            self._buffers["_wavelength_weights"] = w
        else:
            self.register_buffer("_wavelength_weights", w, persistent=False)
        self._RebuildAfterSet()

    def SetWavelength(self, wavelength, weights=None):
        """
        Atomically update sensing ``wavelength`` (m) and optional spectral
        ``weights``, invalidating cached MFT kernels and refreshing the
        reference frame once.
        """
        t = self._parse_wavelength_tensor(wavelength)
        w = self._validate_wavelength_weights(weights, n_wave=int(t.numel()))
        if "_wavelength" in self._buffers:
            self._buffers["_wavelength"] = t
        else:
            self.register_buffer("_wavelength", t, persistent=False)
        if "_wavelength_weights" in self._buffers:
            self._buffers["_wavelength_weights"] = w
        else:
            self.register_buffer("_wavelength_weights", w, persistent=False)
        self._sync_sampling_from_pixel_scale(t)
        self._clear_mft_cache()
        if getattr(self, "initialized", False):
            self.RebuildMaskAndReference()

    @property
    def wavenumber(self):
        """Wavenumber ``2 * pi / wavelength`` with shape ``(1, Nwavelength, 1, 1)``."""
        return 2.0 * torch.pi / self._wavelength.reshape(1, -1, 1, 1)

    @property
    def subapFoV(self):
        """Subaperture field of view in ``lambda_c / d_sub`` (``nPixPerSubap / sampling``)."""
        val = float(self.nPixPerSubap) / self.sampling
        if torch.is_tensor(val) and not val.requires_grad:
            return float(val.detach().item())
        return val

    @subapFoV.setter
    def subapFoV(self, value):
        self.SetSubapFoV(value)

    @property
    def pixelScale(self):
        """Detector pixel angular plate scale in ``arcsec / px``."""
        if self._pixel_scale_rad is not None:
            val = self._pixel_scale_rad * _RAD2ARCSEC
        else:
            wl = self._wavelength
            lambda_c = 0.5 * (wl.min() + wl.max())
            val = ((lambda_c / float(self.d_sub)) / self.sampling) * _RAD2ARCSEC
        if torch.is_tensor(val) and not val.requires_grad:
            return float(val.detach().item())
        return val

    @pixelScale.setter
    def pixelScale(self, value):
        self.SetPixelScale(value)

    @property
    def subapFoV_arcsec(self):
        """Subaperture field of view in ``arcsec`` (``nPixPerSubap * pixelScale``)."""
        val = float(self.nPixPerSubap) * self.pixelScale
        if torch.is_tensor(val) and not val.requires_grad:
            return float(val.detach().item())
        return val

    @subapFoV_arcsec.setter
    def subapFoV_arcsec(self, value):
        self.SetSubapFoVArcsec(value)

    def SetSampling(self, sampling):
        """
        Update band-center detector sampling (``px / (lambda_c / d_sub)``) at runtime.

        Accepts a positive float or a differentiable scalar ``torch.Tensor``.
        Clears fixed sky-angle anchoring, invalidates cached MFT kernels, and
        refreshes ``reference_intensity``.
        """
        val = _parse_positive_scale(sampling, "sampling", device=self._current_device())
        self.sampling = val
        self._pixel_scale_rad = None
        self.f_lenslet = None
        self.pixelSize = None
        self._clear_mft_cache()
        self._RebuildAfterSet()

    def SetSubapFoV(self, subap_fov):
        """
        Update subaperture angular FoV in ``lambda_c / d_sub`` at runtime
        (sets ``sampling = nPixPerSubap / subap_fov``).
        """
        val = _parse_positive_scale(subap_fov, "subapFoV", device=self._current_device())
        self.SetSampling(float(self.nPixPerSubap) / val)

    def SetPixelScale(self, pixel_scale_arcsec):
        """
        Update detector plate scale in ``arcsec / px`` at runtime.

        Anchors ``_pixel_scale_rad`` so the physical sky plate scale remains
        invariant if ``wavelength`` is updated later. Accepts a positive float
        or a differentiable scalar ``torch.Tensor``.
        """
        val = _parse_positive_scale(
            pixel_scale_arcsec, "pixelScale", device=self._current_device()
        )
        self._pixel_scale_rad = val / _RAD2ARCSEC
        self.f_lenslet = None
        self.pixelSize = None
        self._sync_sampling_from_pixel_scale(self._wavelength)
        self._clear_mft_cache()
        self._RebuildAfterSet()

    def SetSubapFoVArcsec(self, subap_fov_arcsec):
        """
        Update subaperture angular FoV in ``arcsec`` at runtime
        (sets ``pixelScale = subap_fov_arcsec / nPixPerSubap``).
        """
        val = _parse_positive_scale(
            subap_fov_arcsec, "subapFoV_arcsec", device=self._current_device()
        )
        self.SetPixelScale(val / float(self.nPixPerSubap))

    def MakePupil(self):
        """Build and register the telescope pupil buffer."""
        pupil = MakePupil(
            self.Nres,
            self.device,
            central_obstruction=self.central_obstruction,
            shift_x=self.pupil_shift_x,
            shift_y=self.pupil_shift_y,
            upscale=self.pupil_upscale,
        )
        self.register_buffer("pupil", pupil)
        self.pupil_logical = torch.where(
            self.pupil.reshape(self.Nres * self.Nres) > 0
        )

    def SetPupil(self, pupil, update_valid_subaps=True):
        """
        Attach a custom 2-D ``(Nres, Nres)`` real, non-negative pupil amplitude
        map, refreshing ``pupil``, ``pupil_logical``, ``valid_subaps`` (unless
        explicitly locked via ``WFSParams["validSubaps"]`` or
        ``update_valid_subaps=False``), and ``reference_intensity``.

        Parameters
        ----------
        pupil : torch.Tensor or array-like
            2-D real, finite, non-negative pupil amplitude map of shape
            ``(Nres, Nres)`` with positive total transmission.
        update_valid_subaps : bool, default True
            When ``True`` and no explicit ``validSubaps`` mask was provided at
            construction, recompute ``self.valid_subaps`` from ``lightThreshold``.
        """
        if torch.is_tensor(pupil):
            if torch.is_complex(pupil):
                raise ValueError("pupil must be real-valued, got complex tensor")
        else:
            if np.iscomplexobj(np.asarray(pupil)):
                raise ValueError("pupil must be real-valued, got complex array")

        target_device = self._current_device()
        default_dtype = self._default_float_dtype()
        if torch.is_tensor(pupil) and pupil.is_floating_point():
            target_dtype = torch.promote_types(pupil.dtype, default_dtype)
            pupil_t = pupil.to(device=target_device, dtype=target_dtype)
        else:
            pupil_t = torch.as_tensor(pupil, device=target_device, dtype=default_dtype)

        if pupil_t.dim() != 2 or tuple(pupil_t.shape) != (self.Nres, self.Nres):
            raise ValueError(
                f"pupil must have 2-D shape ({self.Nres}, {self.Nres}), "
                f"got {tuple(pupil_t.shape)}"
            )
        if not torch.isfinite(pupil_t).all():
            raise ValueError("pupil must contain only finite values")
        if torch.any(pupil_t < 0):
            raise ValueError("pupil must be non-negative")
        if not torch.any(pupil_t > 0):
            raise ValueError("pupil must have positive total transmission")

        self.register_buffer("pupil", pupil_t)
        self.pupil_logical = torch.where(
            self.pupil.reshape(self.Nres * self.Nres) > 0
        )

        if update_valid_subaps and not self._explicit_valid_subaps:
            self.register_buffer("valid_subaps", self._compute_valid_subaps())

        self._RebuildAfterSet()

    def _extrapolate_opd_mask_edges(self, opd, amp):
        """Vectorized 8-connected 1-pixel linear OPD extrapolation onto strictly
        zero-amplitude (``amp == 0``) exterior pixels prior to spatial interpolation.

        For exterior pixels adjacent (across all 8 cardinal and diagonal offsets)
        to illuminated support ``S = (amp.detach() > 0)``, populates OPD with the
        mean of ``2 * P1 - P2`` over all directions where both 1-step (``P1``) and
        2-step (``P2``) neighbors lie inside ``S``, falling back to the mean of
        1-step interior neighbors when no 2-step pair exists. Purely linear in
        ``opd`` (:math:`C^\\infty` Jacobian) and a fast no-op when ``amp > 0``
        everywhere (preserving smooth :func:`MakeSpiderPupil` gradients).
        """
        S = amp.detach() > 0
        if bool(S.all()) or not bool(S.any()):
            return opd

        H, W = opd.shape[-2], opd.shape[-1]
        opd_pad = F.pad(opd, (2, 2, 2, 2))
        s_pad = F.pad(S.to(dtype=opd.dtype), (2, 2, 2, 2), value=0.0)

        lin_sum = torch.zeros_like(opd)
        lin_cnt = torch.zeros_like(s_pad[..., 2 : 2 + H, 2 : 2 + W])
        nn_sum = torch.zeros_like(opd)
        nn_cnt = torch.zeros_like(lin_cnt)

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y1, x1 = 2 + dy, 2 + dx
                y2, x2 = 2 + 2 * dy, 2 + 2 * dx

                s1 = s_pad[..., y1 : y1 + H, x1 : x1 + W]
                s2 = s_pad[..., y2 : y2 + H, x2 : x2 + W]
                s12 = s1 * s2

                p1 = opd_pad[..., y1 : y1 + H, x1 : x1 + W]
                p2 = opd_pad[..., y2 : y2 + H, x2 : x2 + W]

                lin_sum = lin_sum + s12 * (2.0 * p1 - p2)
                lin_cnt = lin_cnt + s12
                nn_sum = nn_sum + s1 * p1
                nn_cnt = nn_cnt + s1

        has_lin = lin_cnt > 0.5
        has_nn = nn_cnt > 0.5
        lin_val = lin_sum / torch.where(has_lin, lin_cnt, torch.ones_like(lin_cnt))
        nn_val = nn_sum / torch.where(has_nn, nn_cnt, torch.ones_like(nn_cnt))
        extrap = torch.where(has_lin, lin_val, torch.where(has_nn, nn_val, opd))
        return torch.where(S, opd, extrap)

    def _resample_to_subap_grid(self, x):
        """Resample a 4-D ``(B, C, Nres, Nres)`` tensor onto ``(B, C, N_eff, N_eff)``
        via differentiable bilinear interpolation when ``Nres % nSubap != 0``."""
        if self.Nres % self.nSubap == 0:
            return x
        return F.interpolate(
            x,
            size=(self.N_eff, self.N_eff),
            mode="bilinear",
            align_corners=False,
        )

    def _compute_valid_subaps(self):
        """Compute ``(nSubap, nSubap)`` boolean mask from ``self.pupil`` illumination."""
        pupil_4d = (
            self.pupil.detach()
            .to(dtype=self._default_float_dtype())
            .view(1, 1, self.Nres, self.Nres)
        )
        pupil_eff = self._resample_to_subap_grid(pupil_4d)
        sub_pupil = (
            pupil_eff.view(self.nSubap, self.n_sub_px, self.nSubap, self.n_sub_px)
            .permute(0, 2, 1, 3)
        )
        illum = sub_pupil.mean(dim=(-2, -1))
        if self.lightThreshold <= 0.0:
            return illum > 0.0
        return illum >= self.lightThreshold

    def BuildMask(self):
        """Update detector-plane spot-array center metadata from current shift."""
        shift_xy = self.grid_shift.detach().cpu().reshape(2)
        cy = int(round(self.Npix // 2 + float(shift_xy[1].item())))
        cx = int(round(self.Npix // 2 + float(shift_xy[0].item())))
        self.pupil_centers = np.array([[cy, cx]], dtype=np.int32)

    def _RebuildAfterSet(self):
        """Refresh mask metadata and reference intensity after a geometry or
        aberration setter (mirroring ``DeformableMirror._RebuildAfterSet``)."""
        if not getattr(self, "initialized", False):
            return
        if self.training:
            self.BuildMask()
            self.BuildReferenceIntensity()
        else:
            with torch.no_grad():
                self.BuildMask()
                self.BuildReferenceIntensity()

    # ------------------------------------------------------------------
    # Learnable MLA-to-detector misregistration & subaperture aberrations
    # ------------------------------------------------------------------

    @property
    def rotationAngle(self):
        """MLA-to-detector rotation angle in degrees."""
        return self._rotationAngle * 180.0

    @rotationAngle.setter
    def rotationAngle(self, value):
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._rotationAngle.device,
                dtype=self._rotationAngle.dtype,
            ).reshape(1)
            self._rotationAngle.copy_(t / 180.0)
        self._RebuildAfterSet()

    @property
    def grid_shift(self):
        """MLA-to-detector shift ``(shiftX, shiftY)`` in detector pixels along ``(col, row)``."""
        return self._grid_shift * 5.0

    @grid_shift.setter
    def grid_shift(self, value):
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._grid_shift.device,
                dtype=self._grid_shift.dtype,
            )
            if t.numel() != 2:
                raise ValueError(
                    f"grid_shift must have exactly 2 elements (shiftX, shiftY), got shape {tuple(t.shape)}"
                )
            self._grid_shift.copy_(t.reshape(2) / 5.0)
        self._RebuildAfterSet()

    @property
    def radialScaling(self):
        """Fractional radial scaling (``0.01`` corresponds to ``1%``)."""
        return self._radialScaling / 10.0

    @radialScaling.setter
    def radialScaling(self, value):
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._radialScaling.device,
                dtype=self._radialScaling.dtype,
            ).reshape(1)
            self._radialScaling.copy_(t * 10.0)
        self._RebuildAfterSet()

    @property
    def tangentialScaling(self):
        """Fractional tangential scaling (``0.01`` corresponds to ``1%``)."""
        return self._tangentialScaling / 10.0

    @tangentialScaling.setter
    def tangentialScaling(self, value):
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._tangentialScaling.device,
                dtype=self._tangentialScaling.dtype,
            ).reshape(1)
            self._tangentialScaling.copy_(t * 10.0)
        self._RebuildAfterSet()

    @property
    def anamorphosisAngle(self):
        """Anamorphosis principal axis angle in degrees."""
        return self._anamorphosisAngle * 180.0

    @anamorphosisAngle.setter
    def anamorphosisAngle(self, value):
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._anamorphosisAngle.device,
                dtype=self._anamorphosisAngle.dtype,
            ).reshape(1)
            self._anamorphosisAngle.copy_(t / 180.0)
        self._RebuildAfterSet()

    @property
    def flip_lr(self):
        """Whether to mirror the MLA spot array horizontally (left-right)."""
        return self._flip_lr

    @flip_lr.setter
    def flip_lr(self, value):
        self._flip_lr = bool(value)
        self._RebuildAfterSet()

    @property
    def flip_tb(self):
        """Whether to mirror the MLA spot array vertically (top-bottom)."""
        return self._flip_tb

    @flip_tb.setter
    def flip_tb(self, value):
        self._flip_tb = bool(value)
        self._RebuildAfterSet()

    @property
    def per_subap_calibration(self):
        """Whether local subaperture aberrations vary independently per lenslet."""
        return self._per_subap_calibration

    @per_subap_calibration.setter
    def per_subap_calibration(self, value):
        self._per_subap_calibration = bool(value)
        self._RebuildAfterSet()

    @property
    def subapAberrations(self):
        """Local subaperture Zernike aberration amplitudes in meters, shape
        ``(nSubap * nSubap, nSubapModes)``."""
        return self._subapAberrations * 1e-7

    @subapAberrations.setter
    def subapAberrations(self, value):
        n_total = self.nSubap * self.nSubap
        with torch.no_grad():
            t = torch.as_tensor(
                value,
                device=self._subapAberrations.device,
                dtype=self._subapAberrations.dtype,
            )
            if t.dim() == 3 and t.shape == (self.nSubap, self.nSubap, self.nSubapModes):
                t = t.reshape(n_total, self.nSubapModes)
            else:
                t = torch.broadcast_to(t, (n_total, self.nSubapModes)).clone()
            self._subapAberrations.copy_(t / 1e-7)
        self._RebuildAfterSet()

    def ApplyMisreg(self, misreg):
        """Apply an MLA-to-detector misregistration dictionary.

        Expected keys (all optional, defaulting to ``0.0``): ``rotationAngle``
        (deg), ``shiftX`` (detector px), ``shiftY`` (detector px),
        ``anamorphosisAngle`` (deg), ``radialScaling`` (%), and
        ``tangentialScaling`` (%).
        """
        device = self._rotationAngle.device
        dtype = self._rotationAngle.dtype
        with torch.no_grad():
            rot = float(misreg.get("rotationAngle", 0.0))
            sx = float(misreg.get("shiftX", 0.0))
            sy = float(misreg.get("shiftY", 0.0))
            anam = float(misreg.get("anamorphosisAngle", 0.0))
            rad_pct = float(misreg.get("radialScaling", 0.0))
            tan_pct = float(misreg.get("tangentialScaling", 0.0))

            self._rotationAngle.copy_(torch.tensor([rot / 180.0], device=device, dtype=dtype))
            self._grid_shift.copy_(torch.tensor([sx / 5.0, sy / 5.0], device=device, dtype=dtype))
            self._anamorphosisAngle.copy_(torch.tensor([anam / 180.0], device=device, dtype=dtype))
            self._radialScaling.copy_(torch.tensor([(rad_pct / 100.0) * 10.0], device=device, dtype=dtype))
            self._tangentialScaling.copy_(torch.tensor([(tan_pct / 100.0) * 10.0], device=device, dtype=dtype))
        self._RebuildAfterSet()

    def GetMisreg(self):
        """Return ``(misreg, wfs_dict)`` describing current MLA-to-detector
        misregistration and subaperture aberration configuration."""
        shift_xy = self.grid_shift.detach().cpu().reshape(2).tolist()
        misreg = {
            "rotationAngle": float(self.rotationAngle.detach().cpu().item()),
            "shiftX": float(shift_xy[0]),
            "shiftY": float(shift_xy[1]),
            "anamorphosisAngle": float(self.anamorphosisAngle.detach().cpu().item()),
            "radialScaling": float(self.radialScaling.detach().cpu().item() * 100.0),
            "tangentialScaling": float(self.tangentialScaling.detach().cpu().item() * 100.0),
        }
        sampling_val = (
            float(self.sampling.detach().cpu().item())
            if torch.is_tensor(self.sampling)
            else float(self.sampling)
        )
        pixel_scale_rad_val = (
            None
            if self._pixel_scale_rad is None
            else (
                float(self._pixel_scale_rad.detach().cpu().item())
                if torch.is_tensor(self._pixel_scale_rad)
                else float(self._pixel_scale_rad)
            )
        )
        wfs_dict = {
            "FlipLeftRight": bool(self._flip_lr),
            "FlipTopBottom": bool(self._flip_tb),
            "nSubapModes": int(self.nSubapModes),
            "per_subap_calibration": bool(self._per_subap_calibration),
            "sampling": sampling_val,
            "pixelScale_rad": pixel_scale_rad_val,
            "subapAberrations": (
                self.subapAberrations.detach().mean(dim=0).cpu().tolist()
                if self.nSubapModes > 0
                else []
            ),
        }
        return misreg, wfs_dict

    def RoughCalibration(self, target, modes=None, opdOffset=0, pupil=None):
        """Discrete 90-degree rotation and flip search against a bench target.

        Searches the canonical 8-element dihedral symmetry group (rotations
        ``{0, 90, 180, 270}`` deg combined with ``flip_lr in {False, True}``,
        keeping ``flip_tb=False`` to avoid 2-to-1 reflection degeneracies)
        under ``torch.no_grad()`` and updates ``rotationAngle``, ``flip_lr``,
        and ``flip_tb`` in-place.

        Parameters
        ----------
        target : torch.Tensor
            Target 2-D reference frame ``(Ndet, Ndet)`` when ``modes is None``,
            or 3-D bench interaction matrix ``(Nmodes, Ndet, Ndet)`` when
            ``modes`` is provided.
        modes : torch.Tensor, optional
            Modal OPD basis ``(Nmodes, Nres, Nres)`` used to simulate a 3-D
            interaction matrix for comparison against ``target``.
        opdOffset : float or torch.Tensor, default 0
            Static OPD offset forwarded to ``BuildReferenceIntensity`` /
            ``BuildInteractionMatrix``.
        pupil : torch.Tensor, optional
            Optional pupil amplitude mask.

        Returns
        -------
        dict
            Summary of the best discrete configuration found:
            ``{"rotationAngle", "flip_lr", "flip_tb", "loss"}``.
        """
        device = self._current_device()
        dtype = self._default_float_dtype()
        target_t = target.to(device=device, dtype=dtype)

        if modes is not None:
            k = min(5, modes.shape[0], target_t.shape[0])
            modes_sub = modes[:k].to(device=device, dtype=dtype)
            target_cmp = target_t[:k]
        else:
            target_cmp = target_t.squeeze()

        best_loss = float("inf")
        best_cfg = (0.0, False, False)

        # Canonical 8-element D_4 group (flip_tb=False first) prevents
        # floating-point ties between identical matrices such as
        # F(lr=True, tb=False) @ R(90) and F(lr=False, tb=True) @ R(270).
        candidates = [
            (rot, flip_lr, False)
            for flip_lr in (False, True)
            for rot in (0.0, 90.0, 180.0, 270.0)
        ]

        was_init = self.initialized
        self.initialized = False
        try:
            with torch.no_grad():
                for rot, flip_lr, flip_tb in candidates:
                    self._rotationAngle.copy_(
                        torch.tensor([rot / 180.0], device=device, dtype=self._rotationAngle.dtype)
                    )
                    self._flip_lr = flip_lr
                    self._flip_tb = flip_tb
                    self.BuildMask()
                    self.BuildReferenceIntensity(opdOffset=opdOffset, pupil=pupil)

                    if modes is not None:
                        self.BuildInteractionMatrix(
                            modes_sub,
                            pupil=pupil,
                            opdOffset=opdOffset,
                            single_pass=True,
                        )
                        pred = self.iMat.to(dtype=dtype)
                    else:
                        pred = self.reference_intensity.to(dtype=dtype)

                    loss_val = float(F.mse_loss(pred, target_cmp).item())
                    if loss_val < best_loss:
                        best_loss = loss_val
                        best_cfg = (rot, flip_lr, flip_tb)
        finally:
            self.initialized = was_init

        best_rot, best_flip_lr, best_flip_tb = best_cfg
        with torch.no_grad():
            self._rotationAngle.copy_(
                torch.tensor([best_rot / 180.0], device=device, dtype=self._rotationAngle.dtype)
            )
            self._flip_lr = best_flip_lr
            self._flip_tb = best_flip_tb
            self.BuildMask()
            self.BuildReferenceIntensity(opdOffset=opdOffset, pupil=pupil)

        return {
            "rotationAngle": best_rot,
            "flip_lr": best_flip_lr,
            "flip_tb": best_flip_tb,
            "loss": best_loss,
        }

    def CalibrationConfig(self):
        """Return non-``state_dict`` optical settings saved by :meth:`SaveCalibration`."""
        misreg, wfs_dict = self.GetMisreg()
        cfg = dict(wfs_dict)
        cfg["misreg"] = misreg
        cfg["spotCrosstalk"] = bool(self.spotCrosstalk)
        cfg["wavelength"] = self._wavelength.detach().cpu().tolist()
        cfg["wavelengthWeights"] = (
            None
            if self._wavelength_weights is None
            else self._wavelength_weights.detach().cpu().tolist()
        )
        return cfg

    def ApplyCalibrationConfig(self, config):
        """Restore non-``state_dict`` optical settings from ``config`` without
        rebuilding masks or references (:meth:`LoadCalibration` rebuilds afterwards)."""
        if not config:
            return
        self._flip_lr = bool(config.get("FlipLeftRight", self._flip_lr))
        self._flip_tb = bool(config.get("FlipTopBottom", self._flip_tb))
        self._per_subap_calibration = bool(
            config.get("per_subap_calibration", self._per_subap_calibration)
        )
        if "spotCrosstalk" in config:
            self.spotCrosstalk = bool(config["spotCrosstalk"])
        if "wavelength" in config and config["wavelength"] is not None:
            t_wl = self._parse_wavelength_tensor(config["wavelength"])
            self._buffers["_wavelength"] = t_wl
            if "wavelengthWeights" in config:
                self._buffers["_wavelength_weights"] = self._validate_wavelength_weights(
                    config["wavelengthWeights"], n_wave=int(t_wl.numel())
                )
        elif "wavelengthWeights" in config:
            self._buffers["_wavelength_weights"] = self._validate_wavelength_weights(
                config["wavelengthWeights"]
            )
        if "pixelScale_rad" in config:
            ps_rad = config["pixelScale_rad"]
            if ps_rad is not None:
                self._pixel_scale_rad = float(ps_rad)
                self._sync_sampling_from_pixel_scale(self._wavelength)
            else:
                self._pixel_scale_rad = None
                if "sampling" in config and config["sampling"] is not None:
                    self.sampling = float(config["sampling"])
        elif "sampling" in config and config["sampling"] is not None:
            self._pixel_scale_rad = None
            self.sampling = float(config["sampling"])
        if "misreg" in config and isinstance(config["misreg"], dict):
            was_init = self.initialized
            self.initialized = False
            try:
                self.ApplyMisreg(config["misreg"])
            finally:
                self.initialized = was_init
        self._clear_mft_cache()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Preserve persistent ``pupil`` buffer precision across ``torch.bool``
        (default binary :func:`MakePupil`) and ``float32``/``float64`` (smooth
        :meth:`SetPupil`, e.g. :func:`MakeSpiderPupil`) checkpoints, and refresh
        ``pupil_logical`` from the loaded buffer."""
        pupil_key = prefix + "pupil"
        cur_pupil = self._buffers.get("pupil", None)
        if (
            pupil_key in state_dict
            and cur_pupil is not None
            and torch.is_tensor(state_dict[pupil_key])
        ):
            saved_pupil = state_dict[pupil_key]
            target_dtype = saved_pupil.dtype
            if cur_pupil.device.type == "mps" and target_dtype == torch.float64:
                target_dtype = torch.float32
            if (
                cur_pupil.shape == saved_pupil.shape
                and cur_pupil.dtype != target_dtype
            ):
                self._buffers["pupil"] = torch.empty(
                    saved_pupil.shape,
                    dtype=target_dtype,
                    device=cur_pupil.device,
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        loaded_pupil = self._buffers.get("pupil", None)
        if loaded_pupil is not None and loaded_pupil.numel() == self.Nres * self.Nres:
            self.pupil_logical = torch.where(
                loaded_pupil.reshape(self.Nres * self.Nres) > 0
            )

    def LoadCalibration(self, file_path):
        """Load a calibration checkpoint saved by :meth:`SaveCalibration`."""
        device = self._current_device()
        checkpoint = torch.load(file_path, map_location=device)
        config = dict(checkpoint.get("config", {}))
        if (
            "per_subap_calibration" in checkpoint
            and "per_subap_calibration" not in config
        ):
            config["per_subap_calibration"] = checkpoint["per_subap_calibration"]
        if "misreg" in checkpoint and "misreg" not in config:
            config["misreg"] = checkpoint["misreg"]
        self.ApplyCalibrationConfig(config)
        self.load_state_dict(checkpoint["model"])
        with torch.no_grad():
            self.BuildMask()
            self.BuildReferenceIntensity()

    def BuildReferenceIntensity(self, opdOffset=0, pupil=None, companions=True):
        """Build the noiseless flat-wavefront reference frame ``(Ndet, Ndet)``."""
        temp_use_noise = self.useNoise
        self.useNoise = False
        try:
            dtype = self._default_float_dtype()
            device = self._current_device()
            opd = torch.zeros(
                (1, self.Nres, self.Nres), dtype=dtype, device=device
            ) + opdOffset
            with self._Scene(companions):
                ref = self.Propagator(opd, pupil)
            self.reference_intensity = ref.squeeze(0)
        finally:
            self.useNoise = temp_use_noise

    def _get_upsample_matrices(self, n_eff, device, work_dtype):
        """Build or fetch cached 1-D separable per-subaperture upsampling
        matrices ``(L_opd, L_amp)`` of shape ``(n_eff, n_sub_px)``.

        - ``L_amp`` uses border-clamped bilinear weights in ``[0, 1]`` (zero
          bleed across adjacent lenslet boundaries).
        - ``L_opd`` keeps fractional coordinate ``alpha`` unclamped on the outer
          half-pixel so pure linear wavefront tilts extrapolate with exact slope
          across ``[-1/2, +1/2]`` (falling back to ``L_amp`` when ``n_sub_px == 1``).
        """
        n_sub = self.n_sub_px
        key = (n_sub, n_eff, str(device), work_dtype)
        cached = self._upsample_matrix_cache.get(key)
        if cached is not None:
            self._upsample_matrix_cache.move_to_end(key)
            return cached

        x_r = (
            torch.arange(n_eff, device=device, dtype=work_dtype)
            - (n_eff - 1) / 2.0
        ) / float(n_eff)
        t = x_r * float(n_sub) + (n_sub - 1) / 2.0

        if n_sub == 1:
            L_amp = torch.ones((n_eff, 1), device=device, dtype=work_dtype)
            L_opd = L_amp
        else:
            rows = torch.arange(n_eff, device=device)

            t_c = t.clamp(0.0, float(n_sub - 1))
            i0_a = torch.floor(t_c).long().clamp(0, n_sub - 2)
            alpha_a = t_c - i0_a.to(dtype=work_dtype)
            L_amp = torch.zeros((n_eff, n_sub), device=device, dtype=work_dtype)
            L_amp[rows, i0_a] = 1.0 - alpha_a
            L_amp[rows, i0_a + 1] = alpha_a

            i0_o = torch.floor(t).long().clamp(0, n_sub - 2)
            alpha_o = t - i0_o.to(dtype=work_dtype)
            L_opd = torch.zeros((n_eff, n_sub), device=device, dtype=work_dtype)
            L_opd[rows, i0_o] = 1.0 - alpha_o
            L_opd[rows, i0_o + 1] = alpha_o

        self._upsample_matrix_cache[key] = (L_opd, L_amp)
        if len(self._upsample_matrix_cache) > 16:
            self._upsample_matrix_cache.popitem(last=False)
        return L_opd, L_amp

    def _get_nyquist_mft_kernel(self, n_eff, device, work_dtype):
        """Build or fetch cached achromatic 1-D Nyquist MFT kernel ``(D, D_T)`` of
        shapes ``(n_eff, 2 * n_eff)`` and ``(2 * n_eff, n_eff)`` with
        ``D[p, r] = (1 / n_eff) * exp(-2*pi*i * x_p * (r / 2))``."""
        key = (n_eff, str(device), work_dtype)
        cached = self._nyquist_mft_cache.get(key)
        if cached is not None:
            self._nyquist_mft_cache.move_to_end(key)
            return cached

        n2 = 2 * n_eff
        x_p = (
            torch.arange(n_eff, device=device, dtype=work_dtype)
            - (n_eff - 1) / 2.0
        ) / float(n_eff)
        u_r = 0.5 * torch.arange(n2, device=device, dtype=work_dtype)
        ang = (-2.0 * math.pi) * torch.outer(x_p, u_r)
        D = (
            (1.0 / float(n_eff)) * torch.complex(torch.cos(ang), torch.sin(ang))
        ).contiguous()
        D_T = D.transpose(0, 1).contiguous()

        entry = (D, D_T)
        self._nyquist_mft_cache[key] = entry
        if len(self._nyquist_mft_cache) > 16:
            self._nyquist_mft_cache.popitem(last=False)
        return entry

    def _get_dirichlet_kernel(self, n_eff, M, s_wl, device, work_dtype):
        """Build or fetch cached purely real Dirichlet pixel-integration matrices
        ``(G, G_T)`` of shapes ``(Nwave, M, 2 * n_eff)`` and ``(Nwave, 2 * n_eff, M)``
        integrating the exact band-limited subaperture PSF over detector pixel boxes."""
        cacheable = not s_wl.requires_grad
        if cacheable:
            s_key = tuple(float(v) for v in s_wl.detach().cpu().tolist())
            key = (n_eff, M, s_key, str(device), work_dtype)
            cached = self._mft_kernel_cache.get(key)
            if cached is not None:
                self._mft_kernel_cache.move_to_end(key)
                return cached

        n2 = 2 * n_eff
        Nwave = s_wl.shape[0]
        du = 1.0 / s_wl  # (Nwave,)
        m = torch.arange(M, device=device, dtype=work_dtype)
        u_m = (m.view(1, M) - (M - 1) / 2.0) / s_wl.view(Nwave, 1)  # (Nwave, M)

        if n_eff == 1:
            G = (du.view(Nwave, 1, 1) / float(n2)).expand(Nwave, M, n2).contiguous()
        else:
            q = torch.arange(1, n_eff, device=device, dtype=work_dtype)
            r = torch.arange(n2, device=device, dtype=work_dtype)
            w_sinc = torch.sinc(
                du.view(Nwave, 1, 1) * (q.view(1, 1, -1) / float(n_eff))
            )
            arg_m = (
                (2.0 * math.pi / float(n_eff))
                * u_m.unsqueeze(-1)
                * q.view(1, 1, -1)
            )
            arg_r = (math.pi / float(n_eff)) * q.unsqueeze(-1) * r.unsqueeze(0)
            cos_r = torch.cos(arg_r)
            sin_r = torch.sin(arg_r)
            sum_q = (
                torch.matmul(w_sinc * torch.cos(arg_m), cos_r)
                + torch.matmul(w_sinc * torch.sin(arg_m), sin_r)
            )
            G = ((du.view(Nwave, 1, 1) / float(n2)) * (1.0 + 2.0 * sum_q)).contiguous()

        G_T = G.transpose(-1, -2).contiguous()
        entry = (G, G_T)
        if cacheable:
            self._mft_kernel_cache[key] = entry
            if len(self._mft_kernel_cache) > 16:
                self._mft_kernel_cache.popitem(last=False)
        return entry

    def _PropagateSubapsMFT(
        self,
        total_opd_sub,
        amp_sub,
        wavenumber,
        n_eff,
        s_wl,
        M,
        collapse_wvl,
        work_dtype,
        src_weights=None,
    ):
        """Upsample subapertures (when ``n_eff > n_sub_px``), form complex pupil
        phasors, and propagate via 4 dense BLAS GEMMs (2 complex achromatic
        ``(n_eff, 2 * n_eff)`` Nyquist MFT GEMMs ``D^T @ u_chunk @ D`` and 2 real
        Dirichlet pixel-integration GEMMs ``G(s_wl) @ I_2n @ G(s_wl)^T``) with a
        straight-through non-negative floor, all inside workspace-bounded
        subaperture tile chunks.

        Parameters
        ----------
        total_opd_sub : torch.Tensor
            Coarse subaperture OPD patches in meters of shape
            ``(B_eff, 1 | Nwave, nSubap, nSubap, n_sub_px, n_sub_px)``.
        amp_sub : torch.Tensor
            Coarse subaperture pupil amplitudes of shape
            ``(1 | B_eff, 1 | Nwave, nSubap, nSubap, n_sub_px, n_sub_px)``.
        wavenumber : torch.Tensor
            Wavenumbers ``2 * pi / wavelength`` of shape ``(1, Nwave, 1, 1)``.
        n_eff : int
            Target subaperture MFT pupil grid dimension (``>= n_sub_px``).
        s_wl : torch.Tensor
            Effective detector sampling per wavelength ``(Nwave,)`` in
            pixels per ``lambda / d_sub``.
        M : int
            Target square MLA tile width in detector pixels.
        collapse_wvl : bool
            When ``True``, apply normalized ``wavelengthWeights`` (if set) and
            collapse across ``Nwave`` prior to MLA assembly / detector warping.
        work_dtype : torch.dtype
            Real working floating dtype (``float32`` or ``float64``).
        src_weights : torch.Tensor, optional
            Incoherent scene source contrast weights ``(Nsrc, Nwave)`` when
            off-axis ``Companion`` sources are active (``B_eff = B * Nsrc``).

        Returns
        -------
        torch.Tensor
            Subaperture spot tiles of shape
            ``(B, 1 if (collapse_wvl and Nwave > 1) else Nwave, nSubap, nSubap, M, M)``.
        """
        B_eff = total_opd_sub.shape[0]
        Nsrc = 1 if src_weights is None else int(src_weights.shape[0])
        B_out = B_eff // Nsrc
        Nwave = s_wl.shape[0]
        n_sy, n_sx = total_opd_sub.shape[2], total_opd_sub.shape[3]
        n_sub_px = total_opd_sub.shape[-1]
        device = total_opd_sub.device
        n2 = 2 * n_eff
        n_tiles = n_sy * n_sx

        if n_eff > n_sub_px:
            L_opd, L_amp = self._get_upsample_matrices(n_eff, device, work_dtype)
            L_opd_T = L_opd.transpose(-1, -2).contiguous()
            L_amp_T = L_amp.transpose(-1, -2).contiguous()
        else:
            L_opd = L_amp = L_opd_T = L_amp_T = None

        D, D_T = self._get_nyquist_mft_kernel(n_eff, device, work_dtype)
        G, G_T = self._get_dirichlet_kernel(n_eff, M, s_wl, device, work_dtype)
        wn_5d = wavenumber.view(1, Nwave, 1, 1, 1)

        w_hat = None
        if collapse_wvl and self._wavelength_weights is not None:
            w_spec = self._wavelength_weights.to(device=device, dtype=work_dtype)
            w_hat = (w_spec / w_spec.sum()).view(1, Nwave, 1, 1, 1)

        src_w_view = (
            None
            if src_weights is None
            else src_weights.to(device=device, dtype=work_dtype).view(
                1, Nsrc, Nwave, 1, 1, 1
            )
        )

        real_bytes = 8 if work_dtype == torch.float64 else 4
        complex_bytes = 2 * real_bytes
        bytes_per_tile = max(
            1,
            B_eff
            * Nwave
            * (
                n_eff * n_eff * (complex_bytes + 2 * real_bytes)
                + n2 * n_eff * complex_bytes
                + n2 * n2 * (complex_bytes + real_bytes)
                + M * n2 * real_bytes
            ),
        )
        budget = max(
            1,
            int(getattr(self, "_max_mft_workspace_bytes", _MAX_MFT_WORKSPACE_BYTES)),
        )
        chunk_tiles = max(1, budget // bytes_per_tile)

        opd_flat = total_opd_sub.reshape(
            total_opd_sub.shape[0], total_opd_sub.shape[1], n_tiles, n_sub_px, n_sub_px
        )
        amp_flat = amp_sub.reshape(
            amp_sub.shape[0], amp_sub.shape[1], n_tiles, n_sub_px, n_sub_px
        )
        chunks_out = []
        for t0 in range(0, n_tiles, chunk_tiles):
            opd_chunk = opd_flat[:, :, t0 : t0 + chunk_tiles]
            amp_chunk = amp_flat[:, :, t0 : t0 + chunk_tiles]
            c_tiles = opd_chunk.shape[2]

            if n_eff > n_sub_px:
                opd_chunk = L_opd @ opd_chunk @ L_opd_T
                amp_chunk = L_amp @ amp_chunk @ L_amp_T

            phase_chunk = wn_5d * opd_chunk
            u_chunk = torch.complex(
                amp_chunk * torch.cos(phase_chunk),
                amp_chunk * torch.sin(phase_chunk),
            )
            if u_chunk.shape[0] != B_eff or u_chunk.shape[1] != Nwave:
                u_chunk = u_chunk.expand(B_eff, Nwave, c_tiles, n_eff, n_eff)
            u_chunk = u_chunk.contiguous()
            n_flat = B_eff * Nwave * c_tiles

            # 2 Complex achromatic MFT GEMMs: U_2n = D^T @ u_chunk @ D
            y1 = torch.matmul(u_chunk.reshape(n_flat * n_eff, n_eff), D)
            y1_t = (
                y1.view(n_flat, n_eff, n2)
                .transpose(0, 1)
                .reshape(n_eff, n_flat * n2)
            )
            U_2n = (
                torch.matmul(D_T, y1_t)
                .view(n2, n_flat, n2)
                .transpose(0, 1)
                .reshape(B_eff, Nwave, c_tiles, n2, n2)
            )

            # Nyquist intensity (real^2 + imag^2 avoids 0/0 abs() singularities on dark subaps)
            I_2n = U_2n.real.pow(2) + U_2n.imag.pow(2)
            if w_hat is not None:
                I_2n = I_2n * w_hat

            # 2 Real Dirichlet pixel-integration GEMMs: spots = G @ I_2n @ G^T
            i1 = I_2n.permute(1, 0, 2, 3, 4).reshape(Nwave, B_eff * c_tiles * n2, n2)
            z1 = torch.bmm(i1, G_T)
            z1_t = (
                z1.view(Nwave, B_eff * c_tiles, n2, M)
                .permute(0, 2, 1, 3)
                .reshape(Nwave, n2, B_eff * c_tiles * M)
            )
            z2 = torch.bmm(G, z1_t)
            spots_chunk = z2.view(Nwave, M, B_eff, c_tiles, M).permute(2, 0, 3, 1, 4)

            # Straight-through non-negative floor: >= 0 forward, exact linear Jacobian backward
            spots_chunk = spots_chunk + (
                spots_chunk.clamp_min(0.0) - spots_chunk
            ).detach()

            if src_w_view is not None:
                spots_chunk = (
                    spots_chunk.view(B_out, Nsrc, Nwave, c_tiles, M, M) * src_w_view
                ).sum(dim=1)

            if collapse_wvl and spots_chunk.shape[1] > 1:
                spots_chunk = spots_chunk.sum(dim=1, keepdim=True)
            chunks_out.append(spots_chunk)

        spots_tiles = (
            chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
        )
        out_wvl = spots_tiles.shape[1]
        return spots_tiles.reshape(B_out, out_wvl, n_sy, n_sx, M, M)

    def _assemble_mla_plane(self, spots):
        """Assemble subaperture spot tiles into the ``(B, Nwave, N_mla, N_mla)``
        MLA detector plane (direct tiling or vectorized 2x2 parity overlap-add)."""
        B, Nwave, n_sub, _, M, _ = spots.shape
        P = self.nPixPerSubap

        if not self.spotCrosstalk:
            return (
                spots.permute(0, 1, 2, 4, 3, 5)
                .reshape(B, Nwave, self.N_mla, self.N_mla)
            )

        # Overlap-add via 4 non-overlapping parity subsets (zero Python loop over
        # subapertures, zero in-place writes). M = 2*P for even P and 2*P - 1
        # for odd P so each tile stays centered on (P - 1) / 2 after cropping.
        half_pad = (M - P) // 2
        canvas_size = self.N_mla + 2 * half_pad
        gap = 2 * P - M

        canvas = None
        for ry in (0, 1):
            for rx in (0, 1):
                sub = spots[:, :, ry::2, rx::2, :, :]
                ny, nx = sub.shape[2], sub.shape[3]
                if ny == 0 or nx == 0:
                    continue
                if gap > 0:
                    sub = F.pad(sub, (0, gap, 0, gap))
                block = (
                    sub.permute(0, 1, 2, 4, 3, 5)
                    .reshape(B, Nwave, ny * 2 * P, nx * 2 * P)
                )
                h_block = (ny - 1) * 2 * P + M
                w_block = (nx - 1) * 2 * P + M
                block = block[..., :h_block, :w_block]

                pad_left = rx * P
                pad_right = canvas_size - pad_left - w_block
                pad_top = ry * P
                pad_bottom = canvas_size - pad_top - h_block
                padded = F.pad(block, (pad_left, pad_right, pad_top, pad_bottom))
                canvas = padded if canvas is None else canvas + padded

        return CenterCrop(canvas, self.N_mla)

    def _warp_mla_to_detector(self, I_mla):
        """Differentiably warp the ``(B, Nwave, N_mla, N_mla)`` MLA spot array
        onto the ``(B, Nwave, Npix, Npix)`` detector frame using the analytical
        inverse of ``p_det = F * R(theta_rot) * M(theta_anam, m_rad, m_tan) * p_mla + s``."""
        B = I_mla.shape[0]
        device = I_mla.device
        dtype = I_mla.dtype

        theta_rot = (
            self.rotationAngle.to(device=device, dtype=dtype).squeeze()
            * (math.pi / 180.0)
        )
        theta_anam = (
            self.anamorphosisAngle.to(device=device, dtype=dtype).squeeze()
            * (math.pi / 180.0)
        )
        m_rad = 1.0 + self.radialScaling.to(device=device, dtype=dtype).squeeze()
        m_tan = 1.0 + self.tangentialScaling.to(device=device, dtype=dtype).squeeze()
        shift = self.grid_shift.to(device=device, dtype=dtype).reshape(2)

        fx = -1.0 if self._flip_lr else 1.0
        fy = -1.0 if self._flip_tb else 1.0

        dx = self._det_x.to(device=device, dtype=dtype) - shift[0]
        dy = self._det_y.to(device=device, dtype=dtype) - shift[1]

        qx = fx * dx
        qy = fy * dy

        c_r = torch.cos(theta_rot)
        s_r = torch.sin(theta_rot)
        rx = c_r * qx + s_r * qy
        ry = -s_r * qx + c_r * qy

        inv_rad = 1.0 / m_rad
        inv_tan = 1.0 / m_tan
        c_a = torch.cos(theta_anam)
        s_a = torch.sin(theta_anam)
        m11 = inv_rad * c_a * c_a + inv_tan * s_a * s_a
        m12 = (inv_tan - inv_rad) * s_a * c_a
        m22 = inv_rad * s_a * s_a + inv_tan * c_a * c_a

        x_mla = m11 * rx + m12 * ry
        y_mla = m12 * rx + m22 * ry

        u_norm = (2.0 / float(self.N_mla)) * x_mla
        v_norm = (2.0 / float(self.N_mla)) * y_mla
        grid = (
            torch.stack([u_norm, v_norm], dim=-1)
            .unsqueeze(0)
            .expand(B, -1, -1, -1)
        )
        return F.grid_sample(
            I_mla,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

    def Propagator(self, opd, pupil=None, collapse_wvl=True):
        """
        Simulate Shack-Hartmann spot-array propagation for input OPD aberrations.

        Parameters
        ----------
        opd : torch.Tensor
            Input optical path difference in meters, shape ``(B, Nres, Nres)``
            or ``(B, Nwave, Nres, Nres)``.
        pupil : torch.Tensor, optional
            Pupil amplitude mask of shape ``(Nres, Nres)``, ``(B, Nres, Nres)``,
            or ``(B, Nwave, Nres, Nres)``. Defaults to ``self.pupil``.
        collapse_wvl : bool, default True
            When ``True``, sums intensity across wavelengths and returns
            ``(B, Ndet, Ndet)`` (with optional detector noise if ``self.useNoise``).
            When ``False``, returns the noiseless per-wavelength diagnostic tensor
            of shape ``(B, Nwave, Ndet, Ndet)``, each channel flux-normalized.

        Returns
        -------
        torch.Tensor
            Flux-normalized 2D detector frame ``(B, Ndet, Ndet)`` (or
            ``(B, Nwave, Ndet, Ndet)`` when ``collapse_wvl=False``).
        """
        if opd.dim() == 3:
            opd = opd.unsqueeze(1)
        elif opd.dim() != 4:
            raise ValueError(
                f"opd must have shape (B, [Nwave,] Nres, Nres), got {tuple(opd.shape)}"
            )

        if pupil is None:
            pupil_in = None
        elif pupil.dim() == 2:
            pupil_in = pupil.unsqueeze(0).unsqueeze(0)
        elif pupil.dim() == 3:
            pupil_in = pupil.unsqueeze(1)
        elif pupil.dim() == 4:
            pupil_in = pupil
        else:
            raise ValueError(
                f"pupil must have 2, 3, or 4 dims, got {tuple(pupil.shape)}"
            )

        # Dynamically promote working precision to preserve float64/complex128
        # whenever the module was cast with .double() or float64 inputs are given.
        work_dtype = opd.dtype if opd.is_floating_point() else torch.float32
        if self._wavelength.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, self._wavelength.dtype)
        if (
            self._wavelength_weights is not None
            and self._wavelength_weights.is_floating_point()
        ):
            work_dtype = torch.promote_types(
                work_dtype, self._wavelength_weights.dtype
            )
        if pupil_in is not None and pupil_in.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, pupil_in.dtype)
        if self.pupil.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, self.pupil.dtype)
        work_dtype = torch.promote_types(work_dtype, self._rotationAngle.dtype)
        work_dtype = torch.promote_types(work_dtype, self._subapAberrations.dtype)
        if torch.is_tensor(self.sampling) and self.sampling.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, self.sampling.dtype)
        if (
            torch.is_tensor(self._pixel_scale_rad)
            and self._pixel_scale_rad.is_floating_point()
        ):
            work_dtype = torch.promote_types(work_dtype, self._pixel_scale_rad.dtype)
        for comp in self.companions:
            for comp_v in (comp.separation, comp.angle, comp.contrast):
                if torch.is_tensor(comp_v) and comp_v.is_floating_point():
                    work_dtype = torch.promote_types(work_dtype, comp_v.dtype)

        opd = opd.to(dtype=work_dtype)
        B = opd.shape[0]
        wl = self._wavelength.to(dtype=work_dtype)
        Nwave = wl.shape[0]
        wavenumber = 2.0 * torch.pi / wl.view(1, Nwave, 1, 1)

        if pupil_in is None:
            amp = self.pupil.to(dtype=work_dtype).view(1, 1, self.Nres, self.Nres)
        else:
            amp = (
                self.pupil.to(dtype=work_dtype).view(1, 1, self.Nres, self.Nres)
                * pupil_in.to(dtype=work_dtype)
            )

        src_weights = None
        if self.companions:
            tilts, src_weights = self._SceneTilts(dtype=work_dtype)
            tilts = tilts.to(device=opd.device, dtype=work_dtype)
            src_weights = src_weights.to(device=opd.device, dtype=work_dtype)
            Nsrc = tilts.shape[0]
            opd = (
                opd.unsqueeze(1) + tilts.view(1, Nsrc, 1, self.Nres, self.Nres)
            ).reshape(B * Nsrc, opd.shape[1], self.Nres, self.Nres)
            if amp.shape[0] == B and B > 1:
                amp = amp.repeat_interleave(Nsrc, dim=0)

        # Per-wavelength detector sampling (px / (lambda / d_sub)) and MFT sizing.
        if self._pixel_scale_rad is not None:
            ps_rad = (
                self._pixel_scale_rad.to(device=opd.device, dtype=work_dtype)
                if torch.is_tensor(self._pixel_scale_rad)
                else self._pixel_scale_rad
            )
            s_wl = (wl / float(self.d_sub)) / ps_rad
        else:
            lambda_c = 0.5 * (wl.min() + wl.max())
            s_base = (
                self.sampling.to(device=opd.device, dtype=work_dtype)
                if torch.is_tensor(self.sampling)
                else self.sampling
            )
            s_wl = s_base * (wl / lambda_c)

        P = self.nPixPerSubap
        # For crosstalk, use 2*P when P is even and 2*P - 1 when P is odd so
        # every tile remains symmetrically centered on (P - 1) / 2 after cropping.
        M = (2 * P - (P % 2)) if self.spotCrosstalk else P

        wl_d = self._wavelength.detach().cpu().double()
        if self._pixel_scale_rad is not None:
            ps_d = (
                float(self._pixel_scale_rad.detach().cpu().item())
                if torch.is_tensor(self._pixel_scale_rad)
                else float(self._pixel_scale_rad)
            )
            s_min = float(((wl_d / float(self.d_sub)) / ps_d).min().item())
        else:
            lc_d = float(0.5 * (wl_d.min() + wl_d.max()).item())
            sb_d = (
                float(self.sampling.detach().cpu().item())
                if torch.is_tensor(self.sampling)
                else float(self.sampling)
            )
            s_min = float((sb_d * (wl_d / lc_d)).min().item())

        fov_over_sub = M / s_min
        n_eff = (
            self.n_sub_px
            if (fov_over_sub <= self.n_sub_px + 1e-5)
            else (math.ceil(fov_over_sub - 1e-5) + 2)
        )
        if n_eff > 2048:
            sampling_val = (
                float(self.sampling.detach().item())
                if torch.is_tensor(self.sampling)
                else float(self.sampling)
            )
            raise ValueError(
                f"Derived subaperture MFT/N_fft grid (n_eff={n_eff}, 2*n_eff={2 * n_eff}) exceeds the "
                f"2048 safety limit (n_sub_px={self.n_sub_px}, M={M}, sampling={sampling_val:.4g}). "
                "Check 'sampling' or 'f_lenslet'/'pixelSize'/'D' units (all in meters)."
            )

        non_divisible = self.Nres % self.nSubap != 0
        if non_divisible or n_eff > self.n_sub_px:
            opd = self._extrapolate_opd_mask_edges(opd, amp)

        # Differentiable bilinear resampling before complex phasor formation
        # whenever Nres is not an integer multiple of nSubap.
        opd_eff = self._resample_to_subap_grid(opd)
        amp_eff = self._resample_to_subap_grid(amp)
        if non_divisible and n_eff > self.n_sub_px:
            opd_eff = self._extrapolate_opd_mask_edges(opd_eff, amp_eff)

        # Split into (B, C, nSubap, nSubap, n_sub_px, n_sub_px) subapertures.
        opd_sub = (
            opd_eff.view(
                opd_eff.shape[0],
                opd_eff.shape[1],
                self.nSubap,
                self.n_sub_px,
                self.nSubap,
                self.n_sub_px,
            )
            .permute(0, 1, 2, 4, 3, 5)
        )
        amp_sub = (
            amp_eff.view(
                amp_eff.shape[0],
                amp_eff.shape[1],
                self.nSubap,
                self.n_sub_px,
                self.nSubap,
                self.n_sub_px,
            )
            .permute(0, 1, 2, 4, 3, 5)
        )

        # Add local subaperture Zernike aberrations (j >= 4) in meters of OPD.
        if self.nSubapModes > 0:
            raw_aberr = self._subapAberrations.to(device=opd.device, dtype=work_dtype)
            if self._per_subap_calibration:
                eff_aberr = raw_aberr * 1e-7
            else:
                eff_aberr = (
                    raw_aberr.mean(dim=0, keepdim=True)
                    .expand(self.nSubap * self.nSubap, -1)
                    * 1e-7
                )
            basis = self.subap_zernike_basis.to(device=opd.device, dtype=work_dtype)
            subap_opd = torch.einsum("sm,mhw->shw", eff_aberr, basis).reshape(
                1, 1, self.nSubap, self.nSubap, self.n_sub_px, self.n_sub_px
            )
            total_opd_sub = opd_sub + subap_opd
        else:
            total_opd_sub = opd_sub

        spots = self._PropagateSubapsMFT(
            total_opd_sub,
            amp_sub,
            wavenumber,
            n_eff,
            s_wl,
            M,
            collapse_wvl,
            work_dtype,
            src_weights=src_weights,
        )

        I_mla = self._assemble_mla_plane(spots)
        I_det = self._warp_mla_to_detector(I_mla)

        if collapse_wvl:
            frame = I_det.sum(dim=1)  # (B, Npix, Npix)
        else:
            frame = I_det  # (B, Nwave, Npix, Npix)

        frame = self.BinDetector(frame)  # (B, [Nwave,] Ndet, Ndet)

        # Safe flux normalization: an all-zero pupil yields 0.0 with finite grad.
        total = frame.sum(dim=(-2, -1), keepdim=True)
        nonzero = total > 0
        safe_total = torch.where(nonzero, total, torch.ones_like(total))
        self.frame_no_noise = torch.where(
            nonzero, frame / safe_total, torch.zeros_like(frame)
        )

        if not self.useNoise or not collapse_wvl:
            return self.frame_no_noise

        self.frame_with_noise = self.AddNoiseToFrame()
        return self.frame_with_noise

    def ExtractSlopes(
        self,
        frame,
        threshold=None,
        softness=None,
        window=None,
        valid_mask=True,
    ):
        """
        Extract differentiable subaperture spot centroids from a detector frame.

        Parameters
        ----------
        frame : torch.Tensor
            Detector frame of shape ``(Ndet, Ndet)``, ``(*lead, Ndet, Ndet)``,
            or unbinned ``(*lead, Npix, Npix)``.
        threshold : float, optional
            Smooth softplus intensity threshold (defaults to
            ``self.centroidThreshold``). When ``None``, raw pixel intensities
            are weighted linearly.
        softness : float, optional
            Inverse-temperature scale factor for softplus thresholding
            (defaults to ``self.centroidSoftness``). Scaled internally by
            ``N_mla_det**2`` to match flux-normalized detector frames.
        window : float, optional
            Gaussian window width ``sigma_w`` in detector pixels (defaults to
            ``self.centroidWindow``).
        valid_mask : bool, default True
            When ``True``, zero out centroids on subapertures outside
            ``self.valid_subaps``.

        Returns
        -------
        torch.Tensor
            Centroids of shape ``(*lead, 2, nSubap, nSubap)`` in detector
            pixels relative to each subaperture's geometric center
            ``(P_box - 1) / 2``: channel ``0`` is column ``x``, channel ``1``
            is row ``y``.
        """
        if frame.dim() < 2 or frame.shape[-2] != frame.shape[-1]:
            raise ValueError(
                f"frame must have square trailing dims (..., H, H), got {tuple(frame.shape)}"
            )

        H = frame.shape[-1]
        if self.detector_binning > 1 and H != self.Npix:
            if self.nPixPerSubap % self.detector_binning != 0:
                raise ValueError(
                    f"ExtractSlopes requires nPixPerSubap ({self.nPixPerSubap}) to be divisible "
                    f"by detectorBinning ({self.detector_binning}) on binned detector frames."
                )
            b_eff = self.detector_binning
        else:
            b_eff = 1

        P = self.nPixPerSubap // b_eff
        n_mla_eff = self.N_mla // b_eff
        if H < n_mla_eff:
            raise ValueError(
                f"frame spatial size {H} is smaller than N_mla={n_mla_eff}"
            )

        lead_shape = frame.shape[:-2]
        mla_frame = (
            CenterCrop(frame, n_mla_eff) if H != n_mla_eff else frame
        )

        boxes = (
            mla_frame.reshape(*lead_shape, self.nSubap, P, self.nSubap, P)
            .movedim(-3, -2)
        )  # (*lead, nSubap, nSubap, P, P)

        thr = self.centroidThreshold if threshold is None else float(threshold)
        soft = self.centroidSoftness if softness is None else float(softness)
        win = self.centroidWindow if window is None else float(window)

        if thr is not None:
            if thr < 0.0:
                raise ValueError(f"threshold must be non-negative, got {thr}")
            if soft <= 0.0:
                raise ValueError(f"softness must be positive, got {soft}")
            beta_eff = soft * float(n_mla_eff * n_mla_eff)
            W = F.softplus(beta_eff * (boxes - thr), threshold=40.0) / beta_eff
        else:
            W = boxes

        if b_eff == 1:
            coords = self._subap_box_coords.to(device=W.device, dtype=W.dtype)
        else:
            coords = (
                torch.arange(P, device=W.device, dtype=W.dtype)
                - (P - 1) / 2.0
            )
        if win is not None:
            if win <= 0.0:
                raise ValueError(f"window must be positive, got {win}")
            r2 = coords.view(P, 1).pow(2) + coords.view(1, P).pow(2)
            W = W * torch.exp(-r2 / (2.0 * win * win))

        flux = W.sum(dim=(-2, -1))
        eps = 1e-30 if W.dtype == torch.float64 else 1e-20
        raw_energy = boxes.abs().sum(dim=(-2, -1))
        illuminated = (flux > eps) & (raw_energy > eps)
        safe_flux = torch.where(illuminated, flux, torch.ones_like(flux))

        cx_raw = (W * coords.view(1, P)).sum(dim=(-2, -1)) / safe_flux
        cy_raw = (W * coords.view(P, 1)).sum(dim=(-2, -1)) / safe_flux

        if valid_mask:
            active = illuminated & self.valid_subaps.to(device=W.device)
        else:
            active = illuminated

        zeros = torch.zeros_like(cx_raw)
        cx = torch.where(active, cx_raw, zeros)
        cy = torch.where(active, cy_raw, zeros)
        return torch.stack([cx, cy], dim=-3)

    def GetSlopes(self, opd, pupil=None, subtract_reference=False, **kwargs):
        """
        Propagate ``opd`` and extract differentiable subaperture centroids.

        Parameters
        ----------
        opd : torch.Tensor
            Input OPD in meters, shape ``(B, Nres, Nres)``.
        pupil : torch.Tensor, optional
            Optional pupil amplitude mask.
        subtract_reference : bool, default False
            When ``True``, subtracts centroids of ``self.reference_intensity``
            (building the reference frame first if not yet initialized).
        **kwargs
            Forwarded to :meth:`ExtractSlopes`.

        Returns
        -------
        torch.Tensor
            Centroids of shape ``(B, 2, nSubap, nSubap)`` in detector pixels.
        """
        frame = self(opd, pupil)
        slopes = self.ExtractSlopes(frame, **kwargs)
        if subtract_reference:
            if self.reference_intensity is None:
                if self.training:
                    self.BuildReferenceIntensity()
                else:
                    with torch.no_grad():
                        self.BuildReferenceIntensity()
            ref_frame = self.reference_intensity.to(
                device=slopes.device, dtype=slopes.dtype
            )
            ref_slopes = self.ExtractSlopes(ref_frame, **kwargs)
            slopes = slopes - ref_slopes
        return slopes

    def PackSlopes(self, slopes):
        """
        Pack a slope map ``(*lead, 2, nSubap, nSubap)`` into a 1-D vector
        ``(*lead, 2 * nValidSubap)`` ordered ``[sx_valid, sy_valid]``.
        """
        if slopes.dim() < 3 or slopes.shape[-3:] != (2, self.nSubap, self.nSubap):
            raise ValueError(
                f"slopes must have trailing shape (2, {self.nSubap}, {self.nSubap}), "
                f"got {tuple(slopes.shape)}"
            )
        mask = self.valid_subaps.to(device=slopes.device)
        sx = slopes[..., 0, :, :][..., mask]
        sy = slopes[..., 1, :, :][..., mask]
        return torch.cat([sx, sy], dim=-1)

    def UnpackSlopes(self, packed):
        """
        Unpack a 1-D slope vector ``(*lead, 2 * nValidSubap)`` back into
        ``(*lead, 2, nSubap, nSubap)`` with ``0.0`` on invalid subapertures.
        """
        n_valid = self.nValidSubap
        if packed.dim() < 1 or packed.shape[-1] != 2 * n_valid:
            raise ValueError(
                f"packed must have trailing size {2 * n_valid}, got {tuple(packed.shape)}"
            )
        lead_shape = packed.shape[:-1]
        sx = packed[..., :n_valid]
        sy = packed[..., n_valid:]

        flat_idx = torch.nonzero(
            self.valid_subaps.reshape(-1), as_tuple=False
        ).squeeze(-1).to(device=packed.device)
        idx_expand = flat_idx.view(*([1] * len(lead_shape)), n_valid).expand(
            *lead_shape, n_valid
        )
        zeros = packed.new_zeros(*lead_shape, self.nSubap * self.nSubap)
        sx_map = zeros.scatter(-1, idx_expand, sx).reshape(
            *lead_shape, self.nSubap, self.nSubap
        )
        sy_map = zeros.scatter(-1, idx_expand, sy).reshape(
            *lead_shape, self.nSubap, self.nSubap
        )
        return torch.stack([sx_map, sy_map], dim=-3)

    def CheckPupilGrid(self, npix):
        """ShackHartmannWFS validates its own ``(Nres, nSubap, nPixPerSubap, Npix)``
        grid and supports arbitrary (including odd or non-divisible) ``Nres``."""
        return None

    def BuildInteractionMatrix(
        self,
        modes,
        pupil=None,
        batch_size=30,
        opdOffset=0,
        single_pass=False,
        delta=None,
        companions=True,
    ):
        """
        Build the full-frame 3-D interaction matrix ``self.iMat`` of shape
        ``(Nmodes, Ndet, Ndet)`` using linear-regime push-pull finite differences.

        When ``delta is None``, meter-scaled DM modes (``max(|modes|) <= 1e-4``)
        use ``delta = 0.01`` (matching ``WFS.BuildInteractionMatrix``), while
        unit-scale modal bases (e.g. raw ``Zernike(pupil)``) are automatically
        scaled to a ~0.05 rad peak phase perturbation so subaperture spots stay
        inside the linear sensing regime.
        """
        temp_use_noise = self.useNoise
        self.useNoise = False
        try:
            with self._Scene(companions):
                if delta is None:
                    mode_scale = (
                        float(modes.detach().abs().max().item())
                        if modes.numel() > 0
                        else 0.0
                    )
                    if mode_scale > 1e-4:
                        wl_mean = float(self._wavelength.detach().mean().item())
                        delta = wl_mean / (20.0 * 2.0 * math.pi * mode_scale)
                    else:
                        delta = 0.01
                delta = float(delta)

                if single_pass and self.reference_intensity is None:
                    self.BuildReferenceIntensity(opdOffset, pupil, companions=companions)

                n_modes = modes.shape[0]
                i_mat_parts = []
                for i in range(0, n_modes, batch_size):
                    modes_batch = modes[i : i + batch_size]
                    push = self.Propagator(modes_batch * delta + opdOffset, pupil)
                    if single_pass:
                        pull = self.reference_intensity
                        signal = (push - pull) / delta
                    else:
                        pull = self.Propagator(-modes_batch * delta + opdOffset, pupil)
                        signal = (push - pull) / (2.0 * delta)
                    i_mat_parts.append(signal)

                self.iMat = torch.cat(i_mat_parts, dim=0)
        finally:
            self.useNoise = temp_use_noise


SHWFS = ShackHartmannWFS
