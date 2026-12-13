# Design

## Context

See `proposal.md` (`Why`) for motivation. In PyTorch's Apple Metal (`mps`) backend (`ATen/native/mps/operations/LinearAlgebra.mm`), `torch.linalg.svd` stages the entire input matrix into GPU threadgroup shared memory (`32,768` bytes hard limit = `8,192` `float32` elements). Both `torch.linalg.pinv` and `torch.linalg.lstsq` dispatch through `linalg.svd` on MPS, so any matrix exceeding `32,768` bytes emits a `UserWarning` and synchronously copies to CPU LAPACK SVD.

Across `AI4AO`, there are two distinct linear-algebra patterns affected:
1. **Direct right-hand-side modal projection (`DeformableMirror.MakeZernikeM2C`)**: Solves `M2C = (Z @ pinv(F)).T` inside `torch.no_grad()` where `F = self.IF[:, self.pupil]` has shape `(M, N)` with `M = totalAct << N = N_pupil` (up to `3260 x 51468` = `671 MB`) and `Z` has shape `(K, N)` (`K = nModes`). Materializing `pinv(F)` of shape `(N, M)` is unnecessary and dominated by an $O(M^2 N)$ full rectangular SVD.
2. **Explicit reusable pseudoinverse / small least-squares (7 `pinv` sites + 1 `lstsq` site)**: `WFS.BuildReconstructionMatrix`, `Trainer._modal_projector`, `GDReconstructor.mode_scale_from_dataset`, `GDReconstructor._project_to_dm`, and `TwinCalibrator` (`_init_static_opd`, `_remove_tiptilt`, `_remove_static_tiptilt`), plus `Utils.estimate_psf_sampling` (`lstsq`). Most of these materialize an `(N, K)` projector with `K <= 200` (where CPU `float32` SVD takes `<= 0.35 s`) and one site (`TwinCalibrator._remove_tiptilt`) requires autograd differentiability with respect to `opd`.

## Goals / Non-Goals

**Goals:**
- Compute `DeformableMirror.MakeZernikeM2C` without forming the `(N_pupil, totalAct)` pseudoinverse, achieving double-precision Moore-Penrose accuracy (`~1e-13` before casting back to `dm.IF.dtype`) and pupil-resolution-independent singular-value filtering.
- Eliminate all `linalg.svd: matrix too large to stage in MPS threadgroup memory` warnings across `AI4AO` while preserving exact CPU `float32` behavior and autograd graphs on `mps`.
- Preserve backwards-compatible signatures and return dtypes/devices across `cpu`, `cuda`, and `mps`.

**Non-Goals:**
- Making `DeformableMirror.MakeZernikeM2C` itself autograd-differentiable (`Zernike` and `MakeZernikeM2C` remain calibration-time `torch.no_grad()` modal basis builders, consistent with existing design).
- Replacing PyTorch's native `torch.linalg.pinv` on `cpu` or `cuda`, or on `mps` tensors `<= 32,768` bytes.
- Changing `PhaseDataset.Zernike` polynomial recursion (e.g., radial factorial overflow above ~200 modes is a separate concern outside this change).

## Decisions

### Decision 1: Scale-normalized `float64` symmetric Gram eigensolver (Path 2B) in `MakeZernikeM2C`

Given $F = \text{IF}[:, \text{pupil}] \in \mathbb{R}^{M \times N}$ and $Z = z / k \in \mathbb{R}^{K \times N}$ with SVD $F = U \Sigma V^T$:

$$(Z F^+)^T = U \Sigma^+ V^T Z^T = U (\Sigma^2)^+ U^T (F Z^T) = (F F^T)^+ (F Z^T)$$

We implement `MakeZernikeM2C(self, nModes=None, rcond=1e-5)` as follows:
1. Validate `rcond` (`math.isfinite(rcond) and rcond >= 0`, else raise `ValueError`).
2. Select working solve device: `solve_device = torch.device("cpu") if F.device.type == "mps" else F.device` (since `cpu` and `cuda` support native `float64` `matmul` and `eigh`, while `mps` does not support `float64`).
3. Move `F` and `Z` to `(solve_device, torch.float64)` and normalize by `scale = F64.abs().amax()`:
   - If `scale == 0` (all actuators have zero influence in the pupil), return `torch.zeros((M, K), dtype=F.dtype, device=F.device)` directly without calling `eigh`.
   - Otherwise `Fn = F64 / scale` and `Zn = Z64 / scale`.
4. Form the symmetric `M x M` Gram matrix $G = \frac{1}{2}(F_n F_n^T + (F_n F_n^T)^T)$ and right-hand side $B = F_n Z_n^T$ (`M x K`).
5. Compute `evals, evecs = torch.linalg.eigh(G)`. Because $G$ is positive semidefinite and `eigh` returns ascending eigenvalues, let `max_eval = evals[-1].clamp_min(0.0)` and `thresh = (rcond ** 2) * max_eval`.
6. Invert active eigenvalues via `inv_evals = torch.where(evals > thresh, 1.0 / evals, 0.0)` (using safe `torch.where(mask, 1.0 / evals.clamp_min(1e-300), 0.0)` so zero/negative rounding eigenvalues never divide by zero), compute `M2C64 = evecs @ (inv_evals[:, None] * (evecs.T @ B))`, and cast back `.to(device=F.device, dtype=F.dtype)`.

**Alternatives considered:**
- *Path 2A (`float32` MPS Gram `Fn @ Fn.T` + CPU `float64` `eigh`)*: Faster on 3,260-actuator MPS (`~2.5 s` vs `~8.8 s`), but squaring `Fn` in `float32` limits singular-value dynamic range to $\sqrt{\epsilon_{32}} \approx 3.5 \times 10^{-4}$ and introduces `~2.7e-4` command error relative to `float64` `pinv`. Path 2B (`~8.8 s` on 3,260 actuators, `< 0.02 s` on `<= 500` actuators) preserves full `float64` precision (`~1e-13` match to `float64` `pinv`, `0.0` error after casting to `float32`) down to `rcond = 1e-7`.
- *CPU `torch.linalg.lstsq(F.T, Z.T)`*: Takes `~18.0 s` on ULTIMATE-Subaru (`2x` slower than Path 2B) and uses LAPACK `gelsy` QR pivoting on CPU, which yields slightly worse fit RMS (`8.93 nm` vs `6.04 nm`) and differs across backends.

### Decision 2: Default `rcond = 1e-5` independent of `N_pupil`

PyTorch's default `float32` `pinv` uses `rtol = eps_f32 * max(M, N) = 1.19e-7 * N_pupil`, which reaches `6.14e-3` at `Nres = 256` (`N_pupil = 51,468`) and silently discards 170 valid high-order DM modes (`sv_min / sv_max = 1.28e-3`). Across all repository DMs (including shifted-edge misregistrations), active actuators satisfy `sv_min / sv_max >= 6.9e-4`, while dead or unilluminated actuators sit at `0` (`<= 1e-15` numerically). Setting default `rcond = 1e-5` (corresponding to eigenvalue cutoff `1e-10 * max_eval` in `float64` Gram space) cleanly separates physical actuators from dead/unilluminated ones independently of `Nres`, while allowing callers to pass a larger `rcond` (e.g. `1e-2`) when stronger edge-actuator damping is desired.

### Decision 3: Centralized MPS threadgroup-safe `mps_safe_pinv` / `mps_safe_lstsq` helpers in `AI4AO.Utils`

Define a small constant `_MPS_SVD_THREADGROUP_LIMIT_BYTES = 32768` and two helpers in `AI4AO/Utils.py`:
- `mps_safe_pinv(A, *, atol=None, rtol=None, hermitian=False)` (or forwarding `*args, **kwargs` to `torch.linalg.pinv`): If `A.device.type == "mps"` and `A.numel() * A.element_size() > _MPS_SVD_THREADGROUP_LIMIT_BYTES`, compute `torch.linalg.pinv(A.cpu(), ...).to(device=A.device)`; otherwise call `torch.linalg.pinv(A, ...)` directly.
- `mps_safe_lstsq(A, B, *, rcond=None, driver=None)`: Same byte check on `max(A_bytes, B_bytes)` when `A.device.type == "mps"`, moving `(A, B)` to CPU for `torch.linalg.lstsq` and moving `.solution` back to `A.device`.

Because `.cpu()` and `.to(device)` are standard differentiable PyTorch tensor transfers, autograd backward passes (such as `TwinCalibrator._remove_tiptilt` and any custom differentiable projections) propagate finite gradients back to `mps` tensors transparently without triggering Metal's `linalg.svd` fallback warning.

## Risks / Trade-offs

- **[Risk] Condition-number squaring in $G = F_n F_n^T$** -> **Mitigation**: Accumulating $G$ in `float64` gives machine epsilon $\approx 2.2 \times 10^{-16}$, supporting singular-value ratios down to $\sim 1.5 \times 10^{-8}$ — three orders of magnitude below `rcond = 1e-5` and four orders of magnitude below any active AO DM mode (`~1e-3`).
- **[Risk] Host-device transfer overhead on MPS in `MakeZernikeM2C` and `mps_safe_pinv`** -> **Mitigation**: Both only run once per calibration/setup (`MakeZernikeM2C`, `BuildReconstructionMatrix`, `Trainer.refresh`), never inside per-frame closed-loop rollout steps; moreover, PyTorch's MPS fallback was already performing the same CPU transfer synchronously after emitting a warning.
- **[Risk] Zero-division in `1.0 / evals` inside `torch.where` eager evaluation** -> **Mitigation**: Clamp the denominator inside the division branch (`1.0 / evals.clamp_min(1e-300)`) so masked-out zero or tiny negative eigenvalues never generate `inf`/`nan` intermediates.
