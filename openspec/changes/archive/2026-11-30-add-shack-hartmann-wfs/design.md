# Design

## Context

See `proposal.md` for motivation and `specs/shack-hartmann-wfs/spec.md` for behavioral requirements.

In AI4AO, existing wavefront sensors (`PyramidWFS`, `ZernikeWFS`) subclass `AI4AO.TorchPropagator.WFS` and treat every sensor—even traditionally "slope-based" sensors like the pyramid—as a **2D detector-frame forward model** (`forward(opd, pupil) -> (B, Npix, Npix)`). Downstream calibration (`TwinCalibrator`, `DeformableMirror.RoughCalibration`), reconstruction (`WFS.BuildInteractionMatrix`, `GDReconstructor`, `Trainer`), and physics losses (`Physics_loss`) all rely on that uniform `(B, Npix, Npix)` frame contract and `(Nmodes, Npix, Npix)` 3D interaction-matrix contract.

Three constraints shape `ShackHartmannWFS`:
1. **Pure frame-based philosophy with stateless slope helpers**: keeping `forward` / `Propagator` strictly 2D frame-based (`(B, Npix, Npix)`) lets `TwinCalibrator` and `DeformableMirror` calibrate SH benches with zero modifications while strongly constraining spot-broadening subaperture aberrations ($Z_4$ defocus, $Z_5, Z_6$ astigmatism) that symmetric Center-of-Gravity slopes miss; stateless `ExtractSlopes` / `GetSlopes` methods remain available alongside `forward` like `WFS.GetPSF`.
2. **Coordinate and parameter conventions**: `DeformableMirror` stores optimizer-scaled `O(1)` raw `nn.Parameter`s behind physical `@property` getters/setters and `set_frozen`-aware `train()`/`eval()` overrides, using `(x, y) = (col, row)` for geometric transforms while image grids index `(row, col) = (H, W)`.
3. **Double-precision `gradcheck` and masked-pupil stability**: `TorchPropagator.WFS` hardcodes `torch.float32` / `torch.cfloat` in several base methods; `ShackHartmannWFS` must preserve `float64` / `complex128` dtypes dynamically and avoid `0 / 0` or `0 * inf` `NaN` gradients on dark subapertures.

## Goals / Non-Goals

**Goals:**
- Strictly frame-based `forward` / `Propagator` returning flux-normalized 2D spot-array frames `(B, Npix, Npix)` (identical contract to `PyramidWFS` and `ZernikeWFS`), paired with stateless differentiable `ExtractSlopes(frame)`, `GetSlopes(opd, pupil=None, subtract_reference=False)`, and `PackSlopes` / `UnpackSlopes` helpers.
- Fully vectorized batched `torch.fft.fft2` subaperture propagation across batch, wavelength, and `nSubap x nSubap` lenslets with zero Python loops over subapertures.
- Exact symmetric spot centering at geometric subaperture centers `(nPixPerSubap - 1) / 2` for both even and odd `nPixPerSubap`, continuous spot `sampling` (and polychromatic scaling), and optional `2x`-FoV overlap-add crosstalk.
- Smooth (`C^\infty`-capable) centroid extraction and `NaN`-free backward passes under arbitrary pupil obstructions/masks, verified by `torch.autograd.gradcheck` in `float64`/`complex128`.
- Zero edits to `TwinCalibrator` and `DeformableMirror`, and a single backward-compatible `extract_crop_base` hook in `FramePreprocess`.

**Non-Goals:**
- Fresnel diffraction between adjacent lenslets at the pupil plane (Fraunhofer propagation per lenslet with optional focal-plane spot overlap-add is used instead).
- Refractive glass dispersion of the MLA focal length (broadband propagation assumes an achromatic focal length, matching `ZernikeWFS`'s chromatic convention).
- Modifying full-pupil static NCPA parameterization in `TwinCalibrator` (`ref_opd` / `ref_pupil` already own full-pupil static offsets).

## Decisions

### 1. Pure Frame-Based `WFS` Contract (`PyramidWFS` Philosophy) + Stateless Slope Helpers

`ShackHartmannWFS` subclasses `WFS` and always returns the normalized 2D detector spot-array frame `(B, Npix, Npix)` from `forward` / `Propagator` (with `PoissonNoise` + `RON` applied on detector pixels when `useNoise=True` and `collapse_wvl=True`):
- `self.reference_intensity` has shape `(Npix, Npix)` and `self.iMat` has shape `(Nmodes, Npix, Npix)` (full-pixel / matched-filter SH interaction matrix).
- `TwinCalibrator.fit_pupil_to_reference`, `rough_calibrate_dm`, `fit_dm_and_offsets`, `crosstalk_diagnostic`, `sanity_check_plot`, `DeformableMirror.RoughCalibration`, `GDReconstructor`, and `Physics_loss` work out-of-the-box without rank-switching branches.
- Stateless methods `ExtractSlopes(frame)` and `GetSlopes(opd, pupil=None, subtract_reference=False)` extract differentiable subaperture centroids `(B, 2, nSubap, nSubap)` in detector pixels relative to subaperture centers, and `PackSlopes` / `UnpackSlopes` convert `(B, 2, nSubap, nSubap) <-> (B, 2 * nValidSubap)`.

*Rationale*: By Fourier optics, symmetric subaperture aberrations (such as axial MLA-to-detector defocus $Z_4$ or astigmatism $Z_5, Z_6$) reshape and broaden each 2D spot without shifting its first-moment centroid. Calibrating directly on 2D detector frames simultaneously constrains spot positions (MLA-to-detector shift, rotation, scaling) and 2D spot profiles (subaperture aberrations) while keeping the entire `AI4AO` codebase unified on `(B, Npix, Npix)` frames.

*Alternatives considered*: Stateful `output_mode = "frame" | "slopes"` switching `forward()` between 3D frames and 4D slope tensors (rejected: required invasive 4D shape branches in `DeformableMirror` and `TwinCalibrator`, diverged from `PyramidWFS`'s design, and threw away 2D spot-shape information during calibration).

### 2. Vectorized Subaperture Propagation (`torch.fft.fft2`), Centering, and Crosstalk

```text
(B, Nwave, N_eff, N_eff)
   --> reshape into subapertures: (B, Nwave, nSubap, nSubap, n_sub_px, n_sub_px)
   --> multiply local subaperture aberration phasor exp(1j * k * subap_opd)
   --> zero-pad to N_fft: (B, Nwave, nSubap, nSubap, N_fft, N_fft)
   --> batched fftshift(fft2(ifftshift(..., (-2,-1)), (-2,-1)), (-2,-1))
   --> |ufocal|^2 -> summed-area-table _ResampleSubapSpots onto M x M MLA tiles
   --> tile (spotCrosstalk=False) or 2x overlap-add (spotCrosstalk=True) -> I_mla
```

- **Pupil grid division**: Let `n_sub_px = math.ceil(Nres / nSubap)` and `N_eff = nSubap * n_sub_px`. When `Nres % nSubap == 0`, `(opd, pupil)` are reshaped directly with zero overhead. When `Nres % nSubap != 0`, `opd` and `self.pupil * pupil` are bilinearly interpolated (`F.interpolate(..., size=(N_eff, N_eff), mode="bilinear", align_corners=False)`) *before* complex phasor formation `exp(1j * phase)` to avoid phase-wrapping artifacts.
- **Scale & FFT sizing**: Effective spot sampling at wavelength $\lambda$ is $s(\lambda) = s_0 \cdot (\lambda / \lambda_c)$ pixels per $(\lambda / d_{\mathrm{sub}})$, where $\lambda_c = (\lambda_{\min} + \lambda_{\max}) / 2$, $d_{\mathrm{sub}} = D / n_{\mathrm{subap}}$, and $s_0$ is `WFSParams["sampling"]` (or $(\lambda_c f_{\mathrm{lenslet}} / d_{\mathrm{sub}}) / \text{pixelSize}$ when `f_lenslet` and `pixelSize` are provided). For target MLA tile width $M = \text{nPixPerSubap}$ (`spotCrosstalk=False`) or $M = 2 \cdot \text{nPixPerSubap}$ (`spotCrosstalk=True`), we choose an even FFT grid size
  $$N_{\mathrm{fft}} = 2 \left\lceil \frac{1}{2} \max\!\left(2 n_{\mathrm{sub\_px}} \max_\lambda s(\lambda),\; \frac{M \, n_{\mathrm{sub\_px}}}{\min_\lambda s(\lambda)},\; n_{\mathrm{sub\_px}}\right) \right\rceil$$
  so every wavelength is oversampled ($\ge 2$ FFT bins per detector pixel) and the FFT window spans the full tile FoV.
- **FFT centering & symmetric subaperture resampling**: Zero-padding each `(n_sub_px, n_sub_px)` subaperture patch at center `N_fft // 2` and computing `I_fft = abs(fftshift(fft2(ifftshift(u_pad, (-2, -1)), (-2, -1)), (-2, -1)))**2` places the unaberrated optical axis at FFT bin index `N_fft // 2`, matching `WFS.GetPSF`'s sign convention (`+x` column OPD tilt shifts spots to `+x` columns). To place the unaberrated spot symmetrically at the **geometric center** `(M - 1) / 2` of each $M \times M$ subaperture box (critical for even `nPixPerSubap` and quad-cells so flat-wavefront centroids equal `0.0`), we adapt `WFS._AreaResample`'s `float64` summed-area table (`cumsum` + bilinear `grid_sample` on pixel edges) with output pixel edges anchored on $M / 2$:
  $$\text{edges}(k, \lambda) = \lfloor N_{\mathrm{fft}} / 2 \rfloor + (k - M / 2) \cdot \frac{N_{\mathrm{fft}} / n_{\mathrm{sub\_px}}}{s(\lambda)}, \quad k = 0, \dots, M.$$
  Because $\Delta \phi(\lambda) \propto 1/\lambda$ while $s(\lambda) \propto \lambda$, physical OPD-tilt spot shifts on the detector are strictly achromatic while diffraction widths scale as $\lambda / \lambda_c$.
- **MLA plane assembly**:
  - `spotCrosstalk=False` (default): `M = nPixPerSubap`; tiles reshape/permute directly into `I_mla` `(B, Nwave, N_mla, N_mla)` with `N_mla = nSubap * nPixPerSubap`.
  - `spotCrosstalk=True`: `M = 2 * nPixPerSubap`; each subaperture's `2P x 2P` tile is centered on its subaperture center inside a padded `(N_mla + P, N_mla + P)` canvas and accumulated via vectorized 2x2 stride folding (sum of 4 non-overlapping parity subsets—zero atomics, deterministic gradients), then center-cropped to `(N_mla, N_mla)`.

*Alternatives considered*: Direct unpadded FFT of size `n_sub_px * sampling` (rejected: `n_sub_px` is typically 4–8, restricting `sampling` to coarse quantized steps and breaking continuous `f_lenslet`/`pixelSize` and polychromatic scaling).

### 3. Differentiable MLA-to-Detector Coordinate Warp & `DeformableMirror`-Style Parameters

Geometric misalignment between the MLA spot plane `I_mla` `(N_mla, N_mla)` and the detector frame `I_det` `(Npix, Npix)` (`Npix = ParamsDict.get("Npix", nSubap * nPixPerSubap)`) mirrors `DeformableMirror`:
- Unit-scaled `nn.Parameter`s: `_rotationAngle` (`* 180.0` deg), `_grid_shift` (`* 5.0` detector px, shape `(2,)` as `(shiftX, shiftY)` along `(col, row)`), `_radialScaling` (`/ 10.0`), `_tangentialScaling` (`/ 10.0`), `_anamorphosisAngle` (`* 180.0` deg), plus boolean properties `flip_lr` and `flip_tb`.
- Forward mapping of a spot offset $(x_{\mathrm{mla}}, y_{\mathrm{mla}})$ (in detector pixels from array center) to detector coordinates $(x_{\mathrm{det}}, y_{\mathrm{det}})$ applies the same composition order as `DeformableMirror.GetActuatorPositions()`:
  $$\mathbf{p}_{\mathrm{det}} = \mathbf{F} \, \mathbf{R}(\theta_{\mathrm{rot}}) \, \mathbf{M}(\theta_{\mathrm{anam}}, m_{\mathrm{rad}}, m_{\mathrm{tan}}) \, \mathbf{p}_{\mathrm{mla}} + \mathbf{s}_{\mathrm{shift}}.$$
- To sample `I_mla` onto detector pixel centers via `F.grid_sample(..., mode="bilinear", padding_mode="zeros", align_corners=False)`, we apply the analytical inverse transform $\mathbf{p}_{\mathrm{mla}} = \mathbf{M}^{-1} \mathbf{R}(-\theta_{\mathrm{rot}}) \mathbf{F}^{-1} (\mathbf{p}_{\mathrm{det}} - \mathbf{s}_{\mathrm{shift}})$ to the normalized detector coordinate grid.
- `RoughCalibration(target, modes=None, ...)` searches discrete rotations `{0, 90, 180, 270}` deg and `(flip_lr, flip_tb)` in `{False, True}^2` under `torch.no_grad()` against a target 2D reference frame (or 3D `iMat` when `modes` are supplied).

### 4. Local Subaperture Optical Aberrations (`j >= 4`)

- At construction, `ShackHartmannWFS` builds a local orthonormal Zernike basis `subap_zernike_basis` of shape `(nSubapModes, n_sub_px, n_sub_px)` over the subaperture support for Noll indices $j = 4, \dots, 3 + \text{nSubapModes}$ (`nSubapModes = 3` by default: defocus $Z_4$ and astigmatisms $Z_5, Z_6$), registered as a buffer. Piston ($Z_1$) and tip/tilt ($Z_2, Z_3$) are excluded so local lenslet aberrations are orthogonal to MLA-to-detector shifts/magnification.
- Learnable raw parameter `_subapAberrations` of shape `(nSubap * nSubap, nSubapModes)` is scaled by `1e-7` (`100 nm` per unit raw value) to expose `subapAberrations` in meters (`m`) of OPD.
- Mirroring `DeformableMirror._CollapseIfGlobal`, `per_subap_calibration=False` (default) averages `_subapAberrations` across the subaperture axis before computing `subap_opd`, tying all lenslets; `per_subap_calibration=True` uses each lenslet's own row independently.

### 5. Smooth Centroiding (`ExtractSlopes`) and Masked-Subaperture `NaN` Guarding

Given a detector frame `I` `(B, Npix, Npix)`, the central `(nSubap * P, nSubap * P)` region (`P = nPixPerSubap`) is reshaped into subaperture boxes `boxes` `(B, nSubap, nSubap, P, P)`:
1. **Smooth thresholding (`centroidThreshold`)**:
   - When `centroidThreshold is None` (default): weights `W = boxes` directly (linear, unbiased, exact analytical derivatives).
   - When `centroidThreshold` is set (float $T \ge 0$, with inverse temperature $\beta = \text{centroidSoftness}$):
     $$W = \frac{1}{\beta} \operatorname{softplus}\!\big(\beta (I_{\mathrm{box}} - T)\big),$$
     which is $C^\infty$ smooth everywhere (unlike `ReLU` / hard clamping) and approaches $\max(I_{\mathrm{box}} - T, 0)$ for large $\beta$.
2. **Optional Gaussian windowing (`centroidWindow`)**: if configured with width $\sigma_w$ (pixels), $W \leftarrow W \cdot \exp(-(x_{\mathrm{box}}^2 + y_{\mathrm{box}}^2) / (2 \sigma_w^2))$.
3. **Zero-flux `NaN` protection**: With pixel-center coordinates $x_{\mathrm{box}}, y_{\mathrm{box}} \in [-(P-1)/2, \dots, +(P-1)/2]$ along columns (`dim=-1`) and rows (`dim=-2`):
   $$\text{flux} = \sum_{u,v} W_{u,v}, \quad \text{illuminated} = \text{flux} > \varepsilon,$$
   $$\text{safe\_flux} = \operatorname{where}(\text{illuminated},\; \text{flux},\; \mathbf{1}),$$
   $$c_x = \operatorname{where}\!\left(\text{illuminated} \land \text{valid\_subaps},\; \frac{\sum W \, x_{\mathrm{box}}}{\text{safe\_flux}},\; 0\right), \quad c_y = \operatorname{where}\!\left(\text{illuminated} \land \text{valid\_subaps},\; \frac{\sum W \, y_{\mathrm{box}}}{\text{safe\_flux}},\; 0\right).$$
   Sanitizing `safe_flux` *before* division ensures the unselected branch of `torch.where` never evaluates `0 / 0`, preventing `0 * inf = NaN` during autograd backward on unilluminated or runtime-masked subapertures.

### 6. Precision (`float64`/`complex128`) and `FramePreprocess` Seam

- **Dtype preservation for `gradcheck`**: All coordinate grids, `valid_subaps`, `pupil`, and `subap_zernike_basis` are registered with `register_buffer` (`persistent=False` for derived grids) rather than plain attributes, and `ShackHartmannWFS` promotes `wavelength`/`wavenumber` and complex phasors from module/input dtypes so `.double()` runs natively in `float64`/`complex128` without hitting `WFS.SetMask`'s `torch.cfloat`.
- **`BuildInteractionMatrix` poke amplitude**: `WFS.BuildInteractionMatrix` hardcodes `delta = 1 / 100` (`0.01 m` when unitless Zernikes of std `1.0` are passed directly, wrapping SH spots). `ShackHartmannWFS` overrides `BuildInteractionMatrix(..., delta=None)` to scale `delta` safely into the linear sub-radian regime when raw unit-RMS modes are passed while keeping `delta = 0.01` for physical meter-scaled DM modes (`dm(M2C.T)`).
- **`FramePreprocess` compatibility**: `ShackHartmannWFS` sets `self.pupil_centers = np.array([[self.Npix // 2, self.Npix // 2]])` and `self.extract_crop_base = self.nSubap * self.nPixPerSubap`. `FramePreprocess.__init__` reads `base_crop = getattr(wfs, "extract_crop_base", self.Nres)` so `Ncrop = base_crop + Extract_pupils_pad`: unchanged (`Nres + pad`) for `PyramidWFS` and `ZernikeWFS`, and full spot-array `(B, 1, Nout, Nout)` for `ShackHartmannWFS`.

## Risks / Trade-offs

- **[Bench data provided only as RTC slope vectors rather than camera pixels]** -> Built-in `TwinCalibrator` methods fit 2D frames / 3D frame `iMat`s (just like `Rama` and `Ekarus` scatter valid detector pixels into 2D frames). Mitigation: callers with raw valid-pixel bench vectors scatter them onto `(Npix, Npix)` frames identically to `Ekarus`, while callers with slope-only tables can still optimize custom losses using `wfs.GetSlopes(...)` and `wfs.PackSlopes(...)`.
- **[Spot truncation bias on small subaperture boxes]** -> Analytical tilt shift $\Delta x = s_0 (\Delta \mathrm{OPD} / \lambda) (d_{\mathrm{sub}} / D_{\mathrm{tilt}})$ loses outer Airy rings when `nPixPerSubap` is very small, slightly compressing `ExtractSlopes` CoG gain (< 5%). Mitigation: verify analytical tilt tests with adequate `nPixPerSubap` (e.g. `12`), while full-pixel `iMat` calibration naturally accounts for pixelation and truncation.
- **[High-order wrap-around when `spotCrosstalk=False` and `N_fft` is tight]** -> Extreme local tilts exceeding the FFT window wrap periodically. Mitigation: `N_fft` oversampling gives headroom beyond `nPixPerSubap`, and `spotCrosstalk=True` provides a `2x` subaperture FoV with zero-padded detector borders.

## Migration Plan

All additions are backward-compatible:
1. `TwinCalibrator`, `DeformableMirror`, `Trainer`, `GDReconstructor`, `PyramidWFS`, and `ZernikeWFS` require zero changes.
2. `ShackHartmannWFS.SaveCalibration` / `LoadCalibration` store both `state_dict` and configuration/misregistration metadata (matching `DeformableMirror`'s pattern) so calibrated SH twins reload deterministically across CPU/GPU devices.
