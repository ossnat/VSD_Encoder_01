"""Intensity-based registration of raw vessel images: moving session → fixed (target) session.

Two stages:

1. **Coarse:** rotation grid (± ``max_rotation_deg``) × phase-correlation shift; the best rigid start by NCC.
2. **Refine, up the ladder:** for each requested type (in the order translation → rigid → similarity → affine →
   projective) maximise the normalized cross-correlation (NCC) inside the fixed-image mask with Powell's method,
   starting from the previous type's solution. Each type therefore fits at least as well as the one below it.

NCC is computed only where the warped moving image has full support (no pixels pulled in from outside the frame).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from src.session_register.fit import phase_cross_correlation
from src.session_register.matrix_transform import (
    N_PARAMS,
    TRANSFORM_TYPES,
    MatrixTransform,
    params_from_local,
)


@dataclass(frozen=True)
class FitResult:
    transform: MatrixTransform
    ncc: float
    n_pixels: int
    n_evals: int


def masked_ncc(fixed: np.ndarray, warped: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    a = np.asarray(fixed, dtype=np.float64)[mask]
    b = np.asarray(warped, dtype=np.float64)[mask]
    if a.size < 10:
        return -1.0, int(a.size)
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return (float(a @ b / d) if d > 1e-12 else -1.0), int(a.size)


def score(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, t: MatrixTransform) -> tuple[float, int]:
    """NCC of ``fixed`` against ``moving`` warped by ``t``, over ``mask`` ∩ full support."""
    warped = t.apply_to_map(moving)
    support = t.apply_to_map(np.ones_like(moving)) > 0.999
    return masked_ncc(fixed, warped, mask & support)


def coarse_rigid(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, *, max_rotation_deg: float = 30.0,
                 step_deg: float = 1.0, center_rc=(49.5, 49.5)) -> MatrixTransform:
    best, best_t = -np.inf, None
    for theta in np.arange(-max_rotation_deg, max_rotation_deg + 1e-9, step_deg):
        rot = MatrixTransform.from_params("rigid", [theta, 0.0, 0.0], center_rc=center_rc,
                                          spatial_size=fixed.shape)
        rotated = rot.apply_to_map(moving, cval=float(np.mean(moving)))
        dy, dx = phase_cross_correlation(fixed, rotated, mask=mask)
        t = MatrixTransform.from_params("rigid", [theta, dy, dx], center_rc=center_rc, spatial_size=fixed.shape)
        s, _ = score(fixed, moving, mask, t)
        if s > best:
            best, best_t = s, t
    return best_t


def register(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, *, types=("rigid", "similarity", "affine"),
             max_rotation_deg: float = 30.0, step_deg: float = 1.0, center_rc=(49.5, 49.5),
             maxiter: int = 4000) -> dict[str, FitResult]:
    """Fit every type in ``types`` (refining up the ladder). Returns ``{type: FitResult}``."""
    unknown = set(types) - set(TRANSFORM_TYPES)
    if unknown:
        raise ValueError(f"unknown transform types {sorted(unknown)}")
    ordered = [t for t in TRANSFORM_TYPES if t in types]
    start = coarse_rigid(fixed, moving, mask, max_rotation_deg=max_rotation_deg, step_deg=step_deg,
                         center_rc=center_rc)
    current_local = start.local()
    out: dict[str, FitResult] = {}
    for kind in ordered:
        x0 = params_from_local(kind, current_local)
        if kind == "translation":            # the coarse start may be rotated; a translation-only fit starts unrotated
            x0 = params_from_local("translation", start.local())

        def cost(p, kind=kind):
            t = MatrixTransform.from_params(kind, p, center_rc=center_rc, spatial_size=fixed.shape)
            return -score(fixed, moving, mask, t)[0]

        steps = {"translation": [1, 1], "rigid": [1, 1, 1], "similarity": [1, 0.02, 1, 1],
                 "affine": [0.02] * 4 + [1, 1], "projective": [0.02] * 4 + [1, 1] + [0.2, 0.2]}[kind]
        res = minimize(cost, x0, method="Powell",
                       options={"maxiter": maxiter, "xtol": 1e-4, "ftol": 1e-7,
                                "direc": np.diag(np.asarray(steps, dtype=np.float64))})
        t = MatrixTransform.from_params(kind, res.x, center_rc=center_rc, spatial_size=fixed.shape)
        s, n = score(fixed, moving, mask, t)
        out[kind] = FitResult(t, s, n, int(res.nfev))
        if kind != "translation":
            current_local = t.local()
    assert all(len(r.transform.params) == N_PARAMS[k] for k, r in out.items())
    return out
