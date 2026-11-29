import math

import numpy as np
import torch  # type: ignore[import]
import torch.nn.functional as F  # type: ignore[import]
from torch.fft import fft2, fftshift, ifftshift  # type: ignore[import]

from .TorchPropagator import WFS
from .Utils import CenterCrop, MakePupil


class ShackHartmannWFS(WFS):
    """
    End-to-end differentiable, frame-based Shack-Hartmann wavefront sensor.

    Follows AI4AO's pure frame-based ``WFS`` contract: ``forward(opd, pupil)``
    and ``Propagator(opd, pupil)`` always return flux-normalized 2D detector
    spot-array frames of shape ``(B, Npix, Npix)`` (or ``(B, Nwave, Npix, Npix)``
    when ``collapse_wvl=False``), propagating all batch elements, wavelengths,
    and ``nSubap x nSubap`` lenslets via vectorized batched ``torch.fft.fft2``.

    Subaperture spot spacing on the detector is controlled either directly by
    ``WFSParams["sampling"]`` in pixels per ``lambda_c / d_sub`` (where
    ``d_sub = D / nSubap`` and ``lambda_c = 0.5 * (wl.min() + wl.max())``), or
    physically by providing both ``WFSParams["f_lenslet"]`` (m) and
    ``WFSParams["pixelSize"]`` (m), which derive
    ``sampling = (lambda_c * f_lenslet / d_sub) / pixelSize``.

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

    def __init__(self, ParamsDict, device):
        """
        Parameters
        ----------
        ParamsDict : dict
            Instrument ``WFSParams`` dictionary. Required keys: ``Nres`` (pupil
            grid pixels), ``D`` (telescope diameter, m), ``Wavelength`` (scalar
            or 1-D sensing wavelengths, m), ``nSubap`` (lenslets per side),
            ``nPixPerSubap`` (detector pixels per lenslet side), ``useNoise``
            (bool), and either ``sampling`` (pixels per ``lambda_c / d_sub``)
            or both ``f_lenslet`` (m) and ``pixelSize`` (m). Optional keys:
            ``centralObstruction`` (default ``0.0``), ``Npix`` (default
            ``nSubap * nPixPerSubap``), ``spotCrosstalk`` (default ``False``),
            ``lightThreshold`` (default ``0.5``), and ``validSubaps`` (boolean
            mask of shape ``(nSubap, nSubap)``).
        device : str or torch.device
            Device on which module buffers and parameters live.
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
        f_lenslet = ParamsDict.get("f_lenslet", None)
        pixel_size = ParamsDict.get("pixelSize", None)
        if (f_lenslet is not None) != (pixel_size is not None):
            raise ValueError(
                "Both 'f_lenslet' and 'pixelSize' must be provided together."
            )

        if f_lenslet is not None and pixel_size is not None:
            f_lenslet = float(f_lenslet)
            pixel_size = float(pixel_size)
            if f_lenslet <= 0:
                raise ValueError(f"f_lenslet must be positive, got {f_lenslet}")
            if pixel_size <= 0:
                raise ValueError(f"pixelSize must be positive, got {pixel_size}")
            wl_init = torch.as_tensor(ParamsDict["Wavelength"], dtype=torch.float64)
            if torch.is_complex(wl_init) or wl_init.dim() > 1 or not torch.all(wl_init > 0):
                raise ValueError("Wavelength must be a positive real scalar or 1-D sequence.")
            wl_init = wl_init.reshape(-1)
            lambda_c = float(0.5 * (wl_init.min() + wl_init.max()).item())
            sampling = (lambda_c * f_lenslet / d_sub) / pixel_size
        else:
            raw_sampling = ParamsDict.get("sampling", None)
            if raw_sampling is None:
                raise ValueError(
                    "WFSParams must specify 'sampling' or both 'f_lenslet' and 'pixelSize'."
                )
            sampling = float(raw_sampling)

        if sampling <= 0:
            raise ValueError(f"sampling must be positive, got {sampling}")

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
        self.crop_size = n_pix
        self.d_sub = d_sub
        self.f_lenslet = f_lenslet
        self.pixelSize = pixel_size
        self.sampling = sampling
        self.spotCrosstalk = bool(ParamsDict.get("spotCrosstalk", False))
        self.lightThreshold = light_threshold
        self.centroidThreshold = centroid_threshold
        self.centroidSoftness = centroid_softness
        self.centroidWindow = centroid_window

        self.n_sub_px = math.ceil(self.Nres / self.nSubap)
        self.N_eff = self.nSubap * self.n_sub_px

        self.pupil_centers = np.array(
            [[self.Npix // 2, self.Npix // 2]], dtype=np.int32
        )
        self.extract_crop_base = self.N_mla

        # Derived subaperture pixel-center coordinates in [-(P-1)/2, +(P-1)/2].
        box_coords = (
            torch.arange(self.nPixPerSubap, device=self.device, dtype=torch.float32)
            - (self.nPixPerSubap - 1) / 2.0
        )
        self.register_buffer("_subap_box_coords", box_coords, persistent=False)

        # Valid subaperture boolean mask (nSubap, nSubap).
        valid_subaps_cfg = ParamsDict.get("validSubaps", None)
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

    @property
    def wavelength(self):
        return self._wavelength

    @wavelength.setter
    def wavelength(self, value):
        """Scalar sensing wavelength (m) or 1-D tensor of wavelengths, preserving
        floating precision (e.g. ``float64``) and autograd graphs."""
        target_device = self._current_device()
        if torch.is_tensor(value):
            if torch.is_complex(value):
                raise ValueError("wavelength must be real and positive")
            if value.is_floating_point():
                t = value.to(device=target_device)
            else:
                t = value.to(device=target_device, dtype=self._default_float_dtype())
        else:
            t = torch.as_tensor(
                value, device=target_device, dtype=self._default_float_dtype()
            )
        if t.dim() > 1:
            raise ValueError(
                "wavelength must be scalar (0-d) or a 1-D tensor of wavelengths"
            )
        if not torch.all(t > 0):
            raise ValueError("wavelength must be real and positive")
        t = t.reshape(-1)
        if "_wavelength" in self._buffers:
            self._buffers["_wavelength"] = t
        else:
            self.register_buffer("_wavelength", t, persistent=False)

        if getattr(self, "initialized", False):
            self.RebuildMaskAndReference()

    @property
    def wavenumber(self):
        """Wavenumber ``2 * pi / wavelength`` with shape ``(1, Nwavelength, 1, 1)``."""
        return 2.0 * torch.pi / self._wavelength.reshape(1, -1, 1, 1)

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
        pupil_4d = self.pupil.to(dtype=torch.float32).view(1, 1, self.Nres, self.Nres)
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
        """No-op focal mask hook required by the ``WFS`` interface."""
        return None

    def BuildReferenceIntensity(self, opdOffset=0, pupil=None):
        """Build the noiseless flat-wavefront reference frame ``(Npix, Npix)``."""
        temp_use_noise = self.useNoise
        self.useNoise = False
        try:
            dtype = self._default_float_dtype()
            device = self._current_device()
            opd = torch.zeros(
                (1, self.Nres, self.Nres), dtype=dtype, device=device
            ) + opdOffset
            ref = self.Propagator(opd, pupil)
            self.reference_intensity = ref.squeeze(0)
        finally:
            self.useNoise = temp_use_noise

    def _ResampleSubapSpots(self, I_fft, scale_wl, M):
        """Flux-conserving summed-area-table resampling of FFT subaperture spots.

        Parameters
        ----------
        I_fft : torch.Tensor
            FFT-plane intensities of shape
            ``(B, Nwave, nSubap, nSubap, N_fft, N_fft)``, with the zero-frequency
            optical axis at index ``N_fft // 2``.
        scale_wl : torch.Tensor
            FFT bins per detector pixel for each wavelength, shape ``(Nwave,)``:
            ``(N_fft / n_sub_px) / s_wl``.
        M : int
            Target square MLA tile width in detector pixels.

        Returns
        -------
        torch.Tensor
            Resampled subaperture spot tiles of shape
            ``(B, Nwave, nSubap, nSubap, M, M)``, in ``I_fft.dtype``, with
            unaberrated spots centered symmetrically at ``(M - 1) / 2``.
        """
        B, Nwave, n_sy, n_sx, N_fft, _ = I_fft.shape
        device = I_fft.device
        orig_dtype = I_fft.dtype

        # Append the periodic Nyquist row/col (index 0) at index N_fft so the
        # (N_fft + 1) x (N_fft + 1) grid is strictly symmetric around N_fft // 2,
        # preserving both exact even/odd reflection symmetry and Parseval energy
        # across the full Nyquist band [0, N_fft].
        I_sym = torch.cat([I_fft, I_fft[..., :1]], dim=-1)
        I_sym = torch.cat([I_sym, I_sym[..., :1, :]], dim=-2)
        N_sym = N_fft + 1

        # Move Nwave to dim 0 so all B * nSubap * nSubap tiles per wavelength
        # share one (M + 1, M + 1, 2) sampling grid in a single grid_sample call.
        flat = (
            I_sym.permute(1, 0, 2, 3, 4, 5)
            .reshape(Nwave, B * n_sy * n_sx, N_sym, N_sym)
            .to(dtype=torch.float64)
        )

        # sat[..., a, b] integrates pixels [0, a) x [0, b), i.e., up to
        # coordinate (a - 0.5, b - 0.5).
        sat = F.pad(flat.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))

        # Pixel edges anchored at geometric center M / 2.0:
        # edges(k, wl) = N_fft // 2 + (k - M / 2.0) * scale_wl
        k = torch.arange(M + 1, device=device, dtype=torch.float64)
        edges = (N_fft // 2) + (k.view(1, -1) - M / 2.0) * scale_wl.to(
            dtype=torch.float64
        ).view(-1, 1)  # (Nwave, M + 1)

        # sat index a = edges + 0.5; align_corners=True maps [0, N_sym] -> [-1, 1].
        norm = 2.0 * (edges + 0.5) / N_sym - 1.0  # (Nwave, M + 1)
        grid = torch.stack(
            [
                norm.unsqueeze(1).expand(-1, M + 1, -1),  # x varies along cols
                norm.unsqueeze(2).expand(-1, -1, M + 1),  # y varies along rows
            ],
            dim=-1,
        )  # (Nwave, M + 1, M + 1, 2)

        corners = F.grid_sample(
            sat,
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )  # (Nwave, B * n_sy * n_sx, M + 1, M + 1)

        out = (
            corners[..., 1:, 1:]
            - corners[..., :-1, 1:]
            - corners[..., 1:, :-1]
            + corners[..., :-1, :-1]
        )
        # Guard tiny negative floating-point cancellation (~ -1e-17) in zero regions.
        out = out.clamp_min(0.0)

        out = (
            out.to(dtype=orig_dtype)
            .reshape(Nwave, B, n_sy, n_sx, M, M)
            .permute(1, 0, 2, 3, 4, 5)
            .contiguous()
        )
        return out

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

    def _fit_to_detector(self, I_mla):
        """Symmetrically pad or center-crop ``I_mla`` from ``N_mla`` to ``Npix``."""
        if self.Npix == self.N_mla:
            return I_mla
        if self.Npix < self.N_mla:
            return CenterCrop(I_mla, self.Npix)
        pad_before = self.Npix // 2 - self.N_mla // 2
        pad_after = self.Npix - self.N_mla - pad_before
        return F.pad(I_mla, (pad_before, pad_after, pad_before, pad_after))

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
            ``(B, Npix, Npix)`` (with optional detector noise if ``self.useNoise``).
            When ``False``, returns the noiseless per-wavelength diagnostic tensor
            of shape ``(B, Nwave, Npix, Npix)``, each channel flux-normalized.

        Returns
        -------
        torch.Tensor
            Flux-normalized 2D detector frame ``(B, Npix, Npix)`` (or
            ``(B, Nwave, Npix, Npix)`` when ``collapse_wvl=False``).
        """
        if opd.dim() == 3:
            opd = opd.unsqueeze(1)
        elif opd.dim() != 4:
            raise ValueError(
                f"opd must have shape (B, [Nwave,] Nres, Nres), got {tuple(opd.shape)}"
            )

        if pupil is None:
            pupil_in = self.pupil.unsqueeze(0).unsqueeze(0)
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
        if pupil_in.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, pupil_in.dtype)
        if self.pupil.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, self.pupil.dtype)

        opd = opd.to(dtype=work_dtype)
        wl = self._wavelength.to(dtype=work_dtype)
        Nwave = wl.shape[0]
        wavenumber = 2.0 * torch.pi / wl.view(1, Nwave, 1, 1)

        amp = (
            self.pupil.to(dtype=work_dtype).view(1, 1, self.Nres, self.Nres)
            * pupil_in.to(dtype=work_dtype)
        )

        # Differentiable bilinear resampling before complex phasor formation
        # whenever Nres is not an integer multiple of nSubap.
        opd_eff = self._resample_to_subap_grid(opd)
        amp_eff = self._resample_to_subap_grid(amp)

        # Form complex pupil field in float32->complex64 or float64->complex128.
        phase = wavenumber * opd_eff  # (B, Nwave, N_eff, N_eff)
        u_pupil = torch.complex(amp_eff * torch.cos(phase), amp_eff * torch.sin(phase))
        B = u_pupil.shape[0]

        # Split into (B, Nwave, nSubap, nSubap, n_sub_px, n_sub_px).
        u_sub = (
            u_pupil.view(
                B, Nwave, self.nSubap, self.n_sub_px, self.nSubap, self.n_sub_px
            )
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
        )

        # Per-wavelength detector sampling (px / (lambda / d_sub)) and FFT grid.
        lambda_c = 0.5 * (wl.min() + wl.max())
        s_wl = self.sampling * (wl / lambda_c)

        P = self.nPixPerSubap
        # For crosstalk, use 2*P when P is even and 2*P - 1 when P is odd so
        # every tile remains symmetrically centered on (P - 1) / 2 after cropping.
        M = (2 * P - (P % 2)) if self.spotCrosstalk else P

        s_max = float(s_wl.max().detach().item())
        s_min = float(s_wl.min().detach().item())
        N_fft = 2 * math.ceil(
            0.5
            * max(
                2.0 * self.n_sub_px * s_max,
                M * self.n_sub_px / s_min,
                float(self.n_sub_px),
            )
        )
        if N_fft > 2048:
            raise ValueError(
                f"Derived subaperture FFT size N_fft={N_fft} exceeds the 2048 safety "
                f"limit (n_sub_px={self.n_sub_px}, M={M}, sampling={self.sampling:.4g}). "
                "Check 'sampling' or 'f_lenslet'/'pixelSize'/'D' units (all in meters)."
            )

        pad_before = N_fft // 2 - self.n_sub_px // 2
        pad_after = N_fft - self.n_sub_px - pad_before
        u_pad = F.pad(u_sub, (pad_before, pad_after, pad_before, pad_after))

        # Batched Fraunhofer propagation per subaperture.
        ufocal = fftshift(
            fft2(ifftshift(u_pad, dim=(-2, -1)), dim=(-2, -1)), dim=(-2, -1)
        )
        # Use real^2 + imag^2 instead of abs()^2 to avoid 0/0 NaN gradients on
        # dark/occluded subapertures where ufocal == 0 + 0j.
        I_fft = (ufocal.real.pow(2) + ufocal.imag.pow(2)) / float(N_fft * N_fft)

        scale_wl = (float(N_fft) / float(self.n_sub_px)) / s_wl
        spots = self._ResampleSubapSpots(I_fft, scale_wl, M)

        I_mla = self._assemble_mla_plane(spots)
        I_det = self._fit_to_detector(I_mla)

        if collapse_wvl:
            frame = I_det.sum(dim=1)  # (B, Npix, Npix)
        else:
            frame = I_det  # (B, Nwave, Npix, Npix)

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
            Detector frame of shape ``(Npix, Npix)`` or ``(*lead, Npix, Npix)``.
        threshold : float, optional
            Smooth softplus intensity threshold (defaults to
            ``self.centroidThreshold``). When ``None``, raw pixel intensities
            are weighted linearly.
        softness : float, optional
            Inverse-temperature scale factor for softplus thresholding
            (defaults to ``self.centroidSoftness``). Scaled internally by
            ``N_mla**2`` to match flux-normalized detector frames.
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
            ``(nPixPerSubap - 1) / 2``: channel ``0`` is column ``x``, channel
            ``1`` is row ``y``.
        """
        if frame.dim() < 2 or frame.shape[-2] != frame.shape[-1]:
            raise ValueError(
                f"frame must have square trailing dims (..., H, H), got {tuple(frame.shape)}"
            )
        if frame.shape[-1] < self.N_mla:
            raise ValueError(
                f"frame spatial size {frame.shape[-1]} is smaller than N_mla={self.N_mla}"
            )

        lead_shape = frame.shape[:-2]
        mla_frame = (
            CenterCrop(frame, self.N_mla)
            if frame.shape[-1] != self.N_mla
            else frame
        )

        P = self.nPixPerSubap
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
            beta_eff = soft * float(self.N_mla * self.N_mla)
            W = F.softplus(beta_eff * (boxes - thr), threshold=40.0) / beta_eff
        else:
            W = boxes

        coords = self._subap_box_coords.to(device=W.device, dtype=W.dtype)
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

    def BuildInteractionMatrix(
        self,
        modes,
        pupil=None,
        batch_size=30,
        opdOffset=0,
        single_pass=False,
        delta=None,
    ):
        """
        Build the full-frame 3-D interaction matrix ``self.iMat`` of shape
        ``(Nmodes, Npix, Npix)`` using linear-regime push-pull finite differences.

        When ``delta is None``, meter-scaled DM modes (``max(|modes|) <= 1e-4``)
        use ``delta = 0.01`` (matching ``WFS.BuildInteractionMatrix``), while
        unit-scale modal bases (e.g. raw ``Zernike(pupil)``) are automatically
        scaled to a ~0.05 rad peak phase perturbation so subaperture spots stay
        inside the linear sensing regime.
        """
        temp_use_noise = self.useNoise
        self.useNoise = False
        try:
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

            if pupil is None:
                pupil = self.pupil.unsqueeze(0)

            if single_pass and self.reference_intensity is None:
                self.BuildReferenceIntensity(opdOffset, pupil)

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
