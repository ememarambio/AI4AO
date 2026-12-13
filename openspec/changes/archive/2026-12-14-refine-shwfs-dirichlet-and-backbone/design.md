# Design

## Context

See `proposal.md` for motivation and capability scope, and `specs/` for behavioral contracts across `wfs-backbone`, `atmosphere-phase-datasets`, and `shack-hartmann-wfs`.

On `feat/shwfs`, `ShackHartmannWFS` was originally written without modifying `AI4AO/TorchPropagator.py`, leaving duplicated `WFS` plumbing and subtle contract mismatches when continuous/differentiable spidered pupils (`MakeSpiderPupil`), off-axis `Companion` scenes, `detectorBinning > 1`, low-SNR readout noise, or wide-FoV ELT subapertures are active. Because `ShackHartmannWFS` is targeting a clean pull request into `main`—and must preserve end-to-end $C^\infty$ PyTorch autograd (`float64`/`complex128` `gradcheck`) for `TwinCalibrator` digital-twin fitting—this design unifies the sensor with `TorchPropagator.WFS` and upgrades subaperture focal integration to an exact 4-GEMM Dirichlet Matrix Fourier Transform.

## Goals / Non-Goals

**Goals:**
- Eliminate smooth-pupil amplitude squaring (`self.pupil ** 2`) and continuous-pupil `A * OPD` corruption across `WFS`, `ShackHartmannWFS`, `InfinitePhaseScreen`, and `PhaseDataset` while keeping `TwinCalibrator.ref_pupil` and scintillated wave amplitudes multiplicative.
- Replace sub-pixel `k x k` midpoint MFT (`mftOversample`) with an exact 4-GEMM Dirichlet MFT on a `2 * n_eff` Nyquist grid, removing `mftOversample` completely and bounding ELT-scale memory via automatic subaperture chunking.
- Eliminate binary-mask subaperture upsampling boundary cliffs via 8-connected 1-pixel linear OPD extrapolation onto strictly zero-amplitude (`amp == 0`) exterior pixels without perturbing smooth `MakeSpiderPupil` gradients.
- Align `ShackHartmannWFS` with `TorchPropagator.WFS` for `AddCompanions` (`_Scene`, `_SceneTilts`), `detectorBinning` (`BinDetector`, `Ndet`), `CalibrationConfig`, smooth low-SNR `AddNoiseToFrame` normalization, and headless `TwinCalibrator` imports.

**Non-Goals:**
- Implementing 3D sodium-layer Laser Guide Star (LGS) elongation kernels (deferred to a dedicated LGS capability).
- Altering `DeformableMirror`, `PyramidWFS`, `ZernikeWFS`, `FocalPlaneWFS`, or `Trainer` public signatures.
- Retaining `mftOversample` as a deprecated alias (it existed only on unmerged `feat/shwfs` commits).

## Decisions

### 1. Exact 4-GEMM Dirichlet Matrix Fourier Transform & Straight-Through Non-Negativity

For a subaperture pupil patch $u_{\mathrm{sub}}[p, q]$ of size $n_{\mathrm{eff}} \times n_{\mathrm{eff}}$ centered at normalized subaperture coordinates $x_p = \frac{p - (n_{\mathrm{eff}} - 1)/2}{n_{\mathrm{eff}}} \in (-\frac{1}{2}, +\frac{1}{2})$, the continuous focal-plane intensity
$$I(u_y, u_x) = \left| \frac{1}{n_{\mathrm{eff}}^2} \sum_{p, q = 0}^{n_{\mathrm{eff}} - 1} u_{\mathrm{sub}}[p, q] \, e^{-2\pi i (x_p u_y + x_q u_x)} \right|^2$$
is periodic in focal angle $u$ (in units of $\lambda / d_{\mathrm{sub}}$, optical axis at $u = 0$) with period $T = n_{\mathrm{eff}}$ and strictly band-limited to integer harmonics $|q| \le n_{\mathrm{eff}} - 1$ cycles per period $T$. Consequently, $N = 2 n_{\mathrm{eff}}$ uniform Nyquist samples $u_r = \frac{r}{2}$ ($r \in \{0, \dots, 2 n_{\mathrm{eff}} - 1\}$) determine $I(u_y, u_x)$ everywhere to machine precision without any $k$-fold sub-pixel oversampling.

```text
u_sub: (..., n_eff, n_eff)   [chunked over subaperture tiles when > ~256 MB]
  |-- 2 Complex MFT GEMMs:  U_2n = D^T @ u_sub @ D,   D in C^(n_eff x 2*n_eff)
  |-- Nyquist Intensity:    I_2n = Re(U_2n)^2 + Im(U_2n)^2
  |-- 2 Real Dirichlet GEMMs: spots = G(s_wl) @ I_2n @ G(s_wl)^T
  |-- Straight-through floor: spots = spots + (spots.clamp_min(0) - spots).detach()
  +-- Optional spectral weights & pre-warp collapse across Nwave
```

1. **Achromatic Nyquist MFT kernel `D`**:
   $$D[p, r] = \frac{1}{n_{\mathrm{eff}}} \exp\!\left(-2\pi i \, x_p \, \frac{r}{2}\right), \qquad p \in \{0, \dots, n_{\mathrm{eff}}-1\}, \; r \in \{0, \dots, 2 n_{\mathrm{eff}}-1\}.$$
   Because $D$ depends only on `(n_eff, device, work_dtype)`—and not on $\lambda$ or `sampling` $s(\lambda)$—it is cached once in an LRU table and applied across all `(B * Nsrc, Nwave, n_tiles)` subapertures simultaneously via two dense BLAS GEMMs (`D^T @ u_sub @ D`), requiring zero `2x` zero-padded input buffers.
2. **Purely real $C^\infty$ Dirichlet pixel-integration matrix `G(s_wl)`**:
   For each wavelength's detector sampling $s(\lambda)$ (`px` per $\lambda / d_{\mathrm{sub}}$), pixel $m \in \{0, \dots, M - 1\}$ is centered at $u_m(\lambda) = \frac{m - (M - 1)/2}{s(\lambda)}$ with width $\Delta u(\lambda) = \frac{1}{s(\lambda)}$. Integrating the unique trigonometric interpolant over $[u_m - \frac{\Delta u}{2}, u_m + \frac{\Delta u}{2}]$ yields the closed-form real matrix $G(\lambda) \in \mathbb{R}^{M \times 2 n_{\mathrm{eff}}}$:
   $$G_{m, r}(\lambda) = \frac{\Delta u(\lambda)}{2 n_{\mathrm{eff}}} \left[ 1 + 2 \sum_{q = 1}^{n_{\mathrm{eff}} - 1} \mathrm{sinc}\!\left(\frac{q \, \Delta u(\lambda)}{n_{\mathrm{eff}}}\right) \cos\!\left(\frac{2\pi q}{n_{\mathrm{eff}}} \left(\frac{r}{2} - u_m(\lambda)\right)\right) \right]$$
   where $\mathrm{sinc}(z) = \frac{\sin(\pi z)}{\pi z}$ (`torch.sinc`). Building $G$ directly from real `torch.sinc` and `torch.cos` avoids `0/0` singularities at $q = 0$, requires no complex FFT calls (100% native on CPU, CUDA, and Apple Silicon `MPS`), is cached when `s_wl` does not require grad, and provides exact analytic gradients with respect to `wavelength`, `sampling`, `subapFoV`, and `pixelScale`.
3. **Straight-through non-negative floor**:
   Oscillating Dirichlet weights can introduce $\sim -10^{-9}$ (`float32`) / $-10^{-17}$ (`float64`) rounding on dark PSF wings. Applying `spots = spots + (spots.clamp_min(0.0) - spots).detach()` guarantees non-negative forward intensities (`frame >= 0`, safe for `PoissonNoise` and `ExtractSlopes`) while keeping the backward Jacobian equal to the exact linear operator $G(\cdot)G^\top$ everywhere (no ReLU kink at zero during `float64` `gradcheck`).
4. **Automatic subaperture tile chunking**:
   Let `n_tiles = nSubap * nSubap`. Given a configurable workspace ceiling (`_MAX_MFT_WORKSPACE_BYTES = 256 * 1024 * 1024`), each chunk processes at most `chunk_tiles = max(1, floor(budget / bytes_per_tile))` subapertures through `D^T @ u_chunk @ D` and `G @ I_chunk @ G^T`, concatenating the compact `(..., M, M)` output tiles. On `68 x 68` ELT MORFEO (`n_eff = 147, 2 * n_eff = 294`), peak MFT workspace drops from `> 11 GB` to `< 300 MB` with identical outputs and autograd graphs.

*Alternatives considered*: Keeping `k x k` sub-pixel midpoint MFT (rejected: `6.5%` Subaru spot error at `k = 2` and `O(1/s_min^2)` memory blowup on wide-FoV sensors); Gauss-Legendre per-pixel quadrature at `k = 2, 3` (rejected: severely under-samples multi-cycle wide-FoV Airy spots, losing `84%` flux on MORFEO); zero-padded `torch.fft.fft2` + hard `clamp_min(0)` (rejected: `3/4`-zero input padding overhead, small-FFT launch overhead, and piecewise-linear ReLU kink).

### 2. Pupil Amplitude Composition, Dataset Binary Support, and 8-Connected Mask-Edge OPD Extrapolation

- **Instrument vs. external pupil amplitude (`WFS` & `ShackHartmannWFS`)**:
  In `WFS._PropagateSource`, `WFS._BuildInteractionMatrix`, `ShackHartmannWFS._PropagateSource`, and `ShackHartmannWFS.BuildInteractionMatrix`, `pupil=None` uses `self.pupil` directly (`amp = self.pupil`), whereas an explicit `pupil` tensor computes `amp = self.pupil * pupil`. This fixes `self.pupil ** 2` amplitude squaring on smooth `MakeSpiderPupil` apertures across all sensors and `FocalPlaneWFS` science cameras while keeping `TwinCalibrator.ref_pupil = exp(log_amp)` (initialized to `1.0`) and atmospheric scintillation multiplicative.
- **Dataset binary support & apodization-weighted piston (`InfinitePhaseScreen` & `PhaseDataset`)**:
  Let `support = (self.pupil > 0).to(dtype=opdMap.dtype)`. `CompressAtmosphere` masks `opdMap = croppedLayeredOPD.sum(dim=0) * support` and subtracts `mean = (opdMap * self.pupil).sum(dim=(-2, -1), keepdim=True) / self.pupilSum` over `support` (`(opdMap - mean) * support`). When `useScintillation=False`, `batch["pupil"]` emits `support.repeat(self.Nphases, 1, 1)`. For default binary `MakePupil`, outputs remain bit-for-bit identical; for continuous `MakeSpiderPupil`, OPD is never scaled by $0 < A < 1$, `self.pupil`-weighted piston is identically zero, and `Trainer` (`wfs(residual_opd, batch["pupil"])`) applies `wfs.pupil` once.
- **8-connected 1-pixel linear OPD extrapolation onto `amp == 0` pixels**:
  Whenever non-divisible resampling (`Nres % nSubap != 0`) or wide-FoV subaperture upsampling (`n_eff > n_sub_px`) is active in `ShackHartmannWFS`, any exterior pixels with strictly zero amplitude (`S = (amp.detach() > 0)`, exterior ring $\partial S = \mathrm{dilate}_{3\times 3}(S) \setminus S$ across all 8 cardinal and diagonal directions $(\Delta y, \Delta x) \in \{-1, 0, +1\}^2 \setminus \{(0, 0)\}$) have their OPD populated prior to interpolation via:
  - the average of linear extrapolations $2 \, \mathrm{opd}[y + \Delta y, x + \Delta x] - \mathrm{opd}[y + 2\Delta y, x + 2\Delta x]$ over all directions where both 1-step and 2-step neighbors lie inside $S$, or
  - the average of nearest-neighbor values $\mathrm{opd}[y + \Delta y, x + \Delta x]$ inside $S$ if no 2-step interior pair exists.
  Using 8-connectivity closes the 2D diagonal staircase leak present in 4-connected schemes; triggering strictly on `amp == 0` leaves positive `erf` tails (`MakeSpiderPupil`, where `amp > 0` everywhere) untouched so finite-difference steps in `(spider_width, spider_angle)` never toggle `S` during `float64` `gradcheck`, while the extrapolation operator itself is a pure linear combination of `opd` ($C^\infty$ in `opd`).

*Alternatives considered*: Thresholding on `amp > 1e-3` (rejected: finite-difference perturbations of smooth pupil parameters can cross a positive threshold and break `gradcheck`); 4-connected dilation (rejected: leaves diagonal staircase corners at `0.0 m`).

### 3. Unified `TorchPropagator.WFS` Hooks: `detectorBinning`, `AddCompanions`, `CalibrationConfig`, and Smooth Centroiding

- **Subclass frame-size hook & `detectorBinning`**:
  `WFS.__init__` resolves `self.Npix = self._InitFrameSize(ParamsDict)` (defaulting to `round(Nres * sampling)` on base `WFS`, overridden by `ShackHartmannWFS` to return its unbinned `Npix = int(ParamsDict.get("Npix", nSubap * nPixPerSubap))`) *before* validating `self.Npix % self.detector_binning == 0` and setting `self.Ndet = self.Npix // self.detector_binning`. In `ShackHartmannWFS.Propagator`, `self.BinDetector(frame)` sums `b x b` blocks linearly after `_warp_mla_to_detector` and before unit-sum normalization and `AddNoiseToFrame`, while `self.extract_crop_base = self.N_mla / self.detector_binning` keeps `FramePreprocess` aligned with `wfs.pupil_centers` (already divided by `detector_binning` in `WFS.pupil_centers`).
- **Smooth differentiable centroiding under binning (`ExtractSlopes`)**:
  `ExtractSlopes(frame)` determines the active MLA extent (`N_mla` when `frame.shape[-1] == Npix`, or `N_mla // detector_binning` when `detector_binning > 1` and `frame.shape[-1] == Ndet`), raising `ValueError` if `nPixPerSubap % detector_binning != 0` on a binned frame. On each `(P_box, P_box)` subaperture box ($P_{\mathrm{box}} = P / b$), pixel centers sit at $c_i = i - (P_{\mathrm{box}} - 1)/2$; optional `softplus` thresholding applies $W = \beta_{\mathrm{eff}}^{-1} \mathrm{softplus}(\beta_{\mathrm{eff}}(\mathrm{boxes} - \mathrm{thr}))$ ($\beta_{\mathrm{eff}} = \mathrm{softness} \cdot N_{\mathrm{mla,det}}^2$), optional Gaussian windowing multiplies $\exp(-r^2 / (2 \sigma_w^2))$, and zero-flux/masked subapertures substitute `safe_flux = torch.where(illuminated, flux, ones)` and `torch.where(active, c_raw, zeros)` so unilluminated subapertures output exact `0.0 px` with finite (`non-NaN`) gradients.
- **Off-axis companions (`AddCompanions`) & `CalibrationConfig`**:
  `ShackHartmannWFS.Propagator` folds `self._SceneTilts()` (`(Nsrc, Nres, Nres)` OPD tilts and `(Nsrc, Nwave)` chromatic contrast weights) into the batch dimension prior to unit-sum normalization whenever `self.companions` is non-empty, and wraps `BuildReferenceIntensity` and `BuildInteractionMatrix` in `with self._Scene(companions):`. Because `_SceneTilts` constructs tilts differentiably in `work_dtype`, gradients flow cleanly to `Companion.separation`, `angle`, and `contrast`. `CalibrationConfig` / `ApplyCalibrationConfig` store SH-specific optical attributes (flips, `nSubapModes`, `per_subap_calibration`, `sampling`, `pixelScale_rad`, `misreg`) on top of `WFS.SaveCalibration` / `LoadCalibration`.
- **Smooth low-SNR `AddNoiseToFrame` denominator & headless `TwinCalibrator`**:
  In `WFS.AddNoiseToFrame`, for `normalize_frame = True`, let $S = \sum_{y, x} I_{\mathrm{noisy}}$ and floor scale $\tau = \max(1.0, \, 0.02 \cdot \mathrm{photons})$ (broadcast-safe tensor). Replacing division by $S$ with $S_{\mathrm{safe}} = \tau \cdot \mathrm{softplus}(S / \tau, \, \mathrm{threshold}=20.0)$ yields $S_{\mathrm{safe}} \equiv S$ identically whenever $S > 20 \tau = 0.4 \cdot \mathrm{photons}$ (preserving exact `1.0` unit sum at normal SNR) while smoothly flooring positive ($> 0$) in RON-dominated frames. In `AI4AO/TwinCalibrator.py`, `from IPython.display import display, clear_output` moves inside `if live_plot:` blocks so top-level `import AI4AO` has zero hard dependency on `IPython`.

## Risks / Trade-offs

- **[Wide-FoV unit typos still creating huge `n_eff`]** → Retain the `n_eff > 2048` safety `ValueError` in `ShackHartmannWFS.Propagator` (`2 * n_eff > 4096`) so accidental meter/millimeter typos in `f_lenslet` or `pixelSize` fail fast with an informative unit hint rather than allocating huge subaperture tensors.
- **[8-connected OPD extrapolation cost inside autograd loops]** → Precompute or vectorize the 8-neighbor shifted stencil ops via slice/pad tensor arithmetic (`F.pad` shifts over the 8 directions, zero Python pixel loops) so forward + backward overhead is `< 0.1 ms` on `256 x 256` pupils across CPU, CUDA, and MPS.
- **[`_SceneTilts` precision in `float64` `gradcheck`]** → Promote `_SceneTilts()` coordinates and companion tensors to `work_dtype` (`float64` when `.double()` or `float64` inputs are active) so companion astrometry/photometry passes `float64` `gradcheck` without `float32` truncation.
