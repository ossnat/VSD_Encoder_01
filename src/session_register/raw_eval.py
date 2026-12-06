"""Fair comparison of registration transforms: held-out score, residual shift in pixels, landmark error in pixels.

The fit maximizes NCC on the mask pixels, so the in-sample NCC always rises with more parameters and cannot choose a
transform type. Three measures that can:

1. **Held-out NCC.** The disk is cut into 4 quadrants. For each quadrant, the transform is fitted on the other three
   and scored (NCC) on the held-out quadrant only. Averaged over the 4 quadrants. A transform with too many
   parameters fits the three quadrants well but extrapolates badly into the fourth.
2. **Residual shift (px), held out.** In the held-out quadrant, the warped moving image is compared with the target
   patch by patch (16×16 px). For each patch, the shift that best re-aligns it (local NCC, sub-pixel) is the
   misalignment left there by the transform. Only patches with 2D structure (vessel branches or crossings, not a
   single straight vessel) are used, because along a straight vessel a shift cannot be measured. A patch with no
   reliable match (best shift ≥ 4 px, or local NCC < 0.5) counts as 4 px, so a bad transform cannot look good by
   having its worst patches dropped. Reported: the median over patches, and the fraction that failed. A perfect transform still shows a small floor (noise, interpolation); the same-day pairs measure it.
3. **Landmark error (px).** Vessel branch points marked by hand in each session's own (unwarped) image
   (``landmarks_file``). Error = distance between where the transform sends a session's point and where the same
   point was marked in the target. Independent of the fit; includes the marking error itself (~0.5–1 px).

A transform that was not fitted on these images (the current script-14 rigid) is scored the same way, with the same
transform for every quadrant.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter, sobel

from src.session_register.matrix_transform import MatrixTransform
from src.session_register.raw_fit import register, score

PATCH_PX = 16
MAX_SHIFT_PX = 4
PATCH_STEP_PX = 4


def quadrant_folds(mask: np.ndarray, center_rc=(49.5, 49.5)) -> list[np.ndarray]:
    """The mask cut into 4 quadrants about ``center_rc`` (one boolean mask per quadrant)."""
    rr, cc = np.mgrid[: mask.shape[0], : mask.shape[1]].astype(float)
    up, left = rr < center_rc[0], cc < center_rc[1]
    return [mask & up & left, mask & up & ~left, mask & ~up & left, mask & ~up & ~left]


def as_matrix(transform, spatial_size=(100, 100)) -> MatrixTransform:
    """Any transform with ``apply_to_points(rows, cols)`` that is affine (e.g. a ``SessionTransform``) as a matrix."""
    src = np.array([[10.0, 10.0], [10.0, 90.0], [90.0, 10.0]])
    r, c = transform.apply_to_points(src[:, 0], src[:, 1])
    a = np.column_stack([src, np.ones(3)])
    m = np.eye(3)
    m[:2] = np.linalg.solve(a, np.column_stack([r, c])).T
    return MatrixTransform(m, "affine", tuple(spatial_size))


# ------------------------------------------------------------------------------------------------ residual shift
def _structure_min_eig(image: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Smaller eigenvalue of the local structure tensor: large only where edges run in two directions."""
    gy, gx = sobel(image, axis=0), sobel(image, axis=1)
    jxx, jyy, jxy = (gaussian_filter(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    tr, det = jxx + jyy, jxx * jyy - jxy ** 2
    return tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))


def patch_centres(fixed: np.ndarray, mask: np.ndarray, *, quantile: float = 0.5) -> np.ndarray:
    """Centres ``(row, col)`` of candidate patches inside ``mask`` with 2D structure (top ``1 - quantile``)."""
    h = PATCH_PX // 2
    eig = _structure_min_eig(fixed)
    rr, cc = np.mgrid[h: fixed.shape[0] - h + 1: PATCH_STEP_PX, h: fixed.shape[1] - h + 1: PATCH_STEP_PX]
    centres = np.column_stack([rr.ravel(), cc.ravel()])
    centres = np.array([p for p in centres if mask[p[0] - h: p[0] + h, p[1] - h: p[1] + h].all()]).reshape(-1, 2)
    if len(centres) == 0:
        return centres
    strength = eig[centres[:, 0], centres[:, 1]]
    disk_strength = eig[mask]
    return centres[strength >= np.quantile(disk_strength, quantile)]


def _local_shift(fixed_patch: np.ndarray, search: np.ndarray) -> tuple[float, float, float] | None:
    """Sub-pixel shift (dy, dx) of ``fixed_patch`` inside ``search`` by NCC; None if the peak is on the border."""
    n, m = MAX_SHIFT_PX, PATCH_PX
    a = fixed_patch - fixed_patch.mean()
    na = np.linalg.norm(a)
    surf = np.full((2 * n + 1, 2 * n + 1), -1.0)
    for i in range(2 * n + 1):
        for j in range(2 * n + 1):
            b = search[i: i + m, j: j + m]
            if not np.isfinite(b).all():
                continue
            b = b - b.mean()
            d = na * np.linalg.norm(b)
            surf[i, j] = float(a.ravel() @ b.ravel() / d) if d > 1e-12 else -1.0
    i, j = np.unravel_index(int(np.argmax(surf)), surf.shape)
    if i in (0, 2 * n) or j in (0, 2 * n):
        return None

    def refine(ym, y0, yp):
        den = ym - 2 * y0 + yp
        return 0.0 if abs(den) < 1e-12 else 0.5 * (ym - yp) / den

    dy = i - n + refine(surf[i - 1, j], surf[i, j], surf[i + 1, j])
    dx = j - n + refine(surf[i, j - 1], surf[i, j], surf[i, j + 1])
    return float(dy), float(dx), float(surf[i, j])


def residual_shifts(fixed: np.ndarray, warped: np.ndarray, centres: np.ndarray, *, min_ncc: float = 0.5) -> np.ndarray:
    """|shift| (px) left at each patch centre between ``fixed`` and ``warped`` (NaN = no reliable match)."""
    h, n = PATCH_PX // 2, MAX_SHIFT_PX
    pad = np.pad(np.asarray(warped, float), n, constant_values=np.nan)
    out = np.full(len(centres), np.nan)
    for k, (r, c) in enumerate(centres):
        res = _local_shift(fixed[r - h: r + h, c - h: c + h], pad[r - h: r + h + 2 * n, c - h: c + h + 2 * n])
        if res is not None and res[2] >= min_ncc:
            out[k] = np.hypot(res[0], res[1])
    return out


# ------------------------------------------------------------------------------------------------ landmarks
def load_landmarks(path: str | Path | None) -> dict[str, dict[str, tuple[float, float]]]:
    """``{session: {landmark_id: (row, col)}}`` in each session's own camera pixels; {} if there is no file."""
    if not path or not Path(path).is_file():
        return {}
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return {str(s): {str(k): (float(v[0]), float(v[1])) for k, v in (pts or {}).items()}
            for s, pts in (raw.get("sessions") or {}).items()}


def landmark_errors(transform, moving_pts: dict, fixed_pts: dict) -> np.ndarray:
    """Distance (px) between the transformed moving landmarks and the same landmarks marked in the target."""
    ids = sorted(set(moving_pts) & set(fixed_pts))
    if not ids:
        return np.array([])
    mr, mc = (np.array([moving_pts[i][k] for i in ids]) for k in (0, 1))
    fr, fc = (np.array([fixed_pts[i][k] for i in ids]) for k in (0, 1))
    r, c = transform.apply_to_points(mr, mc)
    return np.hypot(r - fr, c - fc)


# ------------------------------------------------------------------------------------------------ evaluation
@dataclass
class Evaluation:
    method: str
    ncc_heldout: float            # mean over the 4 quadrants
    resid_px_median: float        # median over all held-out patches; a failed patch counts as MAX_SHIFT_PX
    resid_px_p90: float
    n_patches: int
    n_failed: int                 # patches with no reliable match


def evaluate_heldout(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, *, types, fixed_transforms=None,
                     center_rc=(49.5, 49.5), **fit_kw) -> dict[str, Evaluation]:
    """Held-out NCC and residual shift for every fitted type in ``types`` (refitted per quadrant) and for every
    transform in ``fixed_transforms`` ({name: transform}, scored as given)."""
    fixed_transforms = dict(fixed_transforms or {})
    ncc: dict[str, list[float]] = {}
    shifts: dict[str, list[np.ndarray]] = {}
    for fold in quadrant_folds(mask, center_rc):
        centres = patch_centres(fixed, fold)
        fits = {k: fr.transform for k, fr in register(fixed, moving, mask & ~fold, types=types, center_rc=center_rc,
                                                        **fit_kw).items()}
        for name, t in {**fits, **fixed_transforms}.items():
            ncc.setdefault(name, []).append(score(fixed, moving, fold, t)[0])
            warped = t.apply_to_map(moving, cval=np.nan)
            shifts.setdefault(name, []).append(residual_shifts(fixed, warped, centres))
    out = {}
    for name in ncc:
        s = np.concatenate(shifts[name])
        failed = ~np.isfinite(s)
        s = np.where(failed, float(MAX_SHIFT_PX), s)
        out[name] = Evaluation(name, float(np.mean(ncc[name])),
                               float(np.median(s)) if s.size else np.nan,
                               float(np.quantile(s, 0.9)) if s.size else np.nan, int(s.size), int(failed.sum()))
    return out
