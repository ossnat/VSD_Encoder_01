"""Learn small changes to the Schira map from the training trials ("C+1 + learned Schira"), before the C+1 fit.

Successor of ``geometry_fit.py`` (removed 22/11 with the old mapping) for the revised mapping. One map for all sessions.
Free: a, alpha, stretch r (the two camera anchors stay pinned), then a camera shift, rotation and scale about the centre
of the fit area. Each is kept inside a box around its start value (tanh) with a small penalty.
Objective: for every training stimulus, r over the fit pixels between its outline (|image - background|) sent through
the map and blurred by 2 camera px, and its mean measured map. Shapes and letters weigh half each when both are in
training (each letter @ session is one example); points are skipped, as before. No CNN, no test trial.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from src.retinotopy.revised import RevisedGeometry
from src.retinotopy.visual_field import cartesian_deg_to_image_px
from src.schira_encoding.lut import SchiraLUT

NAMES = ("a", "alpha_thesis", "r", "shift_row_px", "shift_col_px", "rotation_deg", "log_scale")
BOX = np.array([0.30, 0.30, 0.30, 20.0, 20.0, 20.0, 0.20])      # first three: fraction of the start value
PENALTY, BLUR_PX = 0.01, 2.0


@dataclass(frozen=True)
class LearnedGeometry:
    values: dict
    r_before: float
    r_after: float
    n_examples: int
    lut: SchiraLUT


def _stim_px(raw, geom: RevisedGeometry, rows, cols, centre, render_cfg):
    d = BOX * np.tanh(raw)
    g = replace(geom, a=geom.a * (1 + d[0]), alpha_thesis=geom.alpha_thesis * (1 + d[1]), r=geom.r * (1 + d[2]))
    z = (cols - centre[1] - d[4]) + 1j * (rows - centre[0] - d[3])          # undo the camera change
    z = z * np.exp(-1j * np.radians(d[5]) - d[6])
    x, y = g.cam_to_deg(z.imag + centre[0], z.real + centre[1])
    c, r = cartesian_deg_to_image_px(x, y, render_cfg)
    return x, y, r, c, g, d


def learn_geometry(geom: RevisedGeometry, base: SchiraLUT, fit_px: np.ndarray, examples: list[tuple[np.ndarray, np.ndarray, bool]],
                   render_cfg) -> LearnedGeometry:
    """``examples``: (outline image on the stimulus canvas, mean measured map on the fit pixels, is_letter)."""
    rr, cc = np.nonzero(fit_px); pad = 6
    r0, r1, c0, c1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, fit_px.shape[0]), max(cc.min() - pad, 0), min(cc.max() + pad + 1, fit_px.shape[1])
    R, C = np.mgrid[r0:r1, c0:c1].astype(float); inside = fit_px[r0:r1, c0:c1]; centre = (rr.mean(), cc.mean())
    ink = [gaussian_filter(np.asarray(e[0], float), 1.0) for e in examples]
    y = np.stack([np.asarray(e[1], float) for e in examples]); y = y - y.mean(1, keepdims=True); y /= np.linalg.norm(y, axis=1, keepdims=True)
    let = np.array([e[2] for e in examples])
    w = np.where(let, 1 / max(let.sum(), 1), 1 / max((~let).sum(), 1)); w = w / w.sum()

    def rs(raw):
        _, _, sr, sc, _, _ = _stim_px(raw, geom, R, C, centre, render_cfg)
        bad = ~(np.isfinite(sr) & np.isfinite(sc)); at = [np.where(bad, -99, sr), np.where(bad, -99, sc)]
        p = np.stack([gaussian_filter(map_coordinates(k, at, order=1, cval=0.0), BLUR_PX)[inside] for k in ink])
        p = p - p.mean(1, keepdims=True); n = np.linalg.norm(p, axis=1)
        return np.where(n > 1e-9, (p * y).sum(1) / np.maximum(n, 1e-9), 0.0)

    loss = lambda raw: 1 - float(w @ rs(raw)) + PENALTY * float(raw @ raw)
    start = np.zeros(len(BOX))
    best = minimize(loss, start, method="L-BFGS-B", options=dict(maxiter=60, eps=1e-3))
    raw = best.x if best.fun < loss(start) else start
    H, W = np.mgrid[:fit_px.shape[0], :fit_px.shape[1]].astype(float)
    x, yd, sr, sc, g, d = _stim_px(raw, geom, H, W, centre, render_cfg)
    top = base.canvas_size - 0.5 - 1e-6                                     # keep every fit pixel usable: clip to the canvas
    ok = fit_px & np.isfinite(sr) & np.isfinite(sc)
    if (fit_px & ~ok).any():
        raise RuntimeError(f"{int((fit_px & ~ok).sum())} fit pixels have no position on the learned map")
    keep = lambda v: np.where(ok, v, np.nan)
    lut = replace(base, valid=ok, x_deg=keep(x), y_deg=keep(yd), u=keep(H * 0), v=keep(H * 0),
                  stim_row=keep(np.clip(sr, -0.5, top)), stim_col=keep(np.clip(sc, -0.5, top)))
    vals = dict(zip(NAMES, [g.a, g.alpha_thesis, g.r, *d[3:]]))
    vals["n_clipped_px"] = int((fit_px & ((sr < -.5) | (sc < -.5) | (sr > top) | (sc > top))).sum())
    return LearnedGeometry({k: float(v) for k, v in vals.items()}, float(w @ rs(start)), float(w @ rs(raw)), len(ink), lut)
