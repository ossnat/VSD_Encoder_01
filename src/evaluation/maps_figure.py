"""One figure layout for measured against predicted mean maps (scripts 37, 38).

Rows: stimuli. Column 1: the measured mean map; next columns: one predicted mean map per model / run. Maps are F/F0
ratios near 1, shown as (F/F0 - 1) x 1e4. Each row shares one colour scale set by the measured map, so the
predictions' amplitude is comparable to the data; each prediction is labelled with its spatial r against the
measured map inside the mask.

``cmap="RdBu_r"``: diverging, centred on 0, +-99th percentile of |measured|. ``cmap="mapgeog"``: the repo's VSD
colormap (``src.plotting_colormaps``), measured 2nd to 99.5th percentile (as script 32).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.plotting_colormaps import VSD_CMAP, register_mapgeog


def spatial_r(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def plot_maps_grid(rows: list[str], measured: dict, columns: list[tuple[str, dict]], mask: np.ndarray, out: Path,
                   *, cmap: str = "RdBu_r", title: str = "", row_notes: dict | None = None, offset: float = 1.0,
                   unit_label: str = "(F/F0 − 1) × 1e4", outlines: dict | None = None,
                   measured_title: str = "measured\n(mean of test trials)") -> Path:
    """rows: stimulus ids; measured: {id: 2D map}; columns: [(title, {id: 2D map})]; mask: 2D bool (scored pixels).
    Pixels outside ``mask`` are not shown. Values are shown as (v - offset) x 1e4 (offset 0 for maps that are already
    differences). ``outlines``: {id: 2D bool} drawn as a contour on every panel of that row (e.g. the footprint)."""
    register_mapgeog()
    cm = plt.get_cmap(cmap)
    if cmap == VSD_CMAP:
        cm = cm.with_extremes(bad=cm(0.0))
    rr, cc = np.nonzero(mask)
    r0, r1, c0, c1 = max(rr.min() - 3, 0), rr.max() + 4, max(cc.min() - 3, 0), cc.max() + 4

    def show(v):
        m = np.where(mask, (np.asarray(v, np.float64) - offset) * 1e4, np.nan)
        return m[r0:r1, c0:c1]

    ncol = 1 + len(columns)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.1 * ncol + 0.8, 1.85 * len(rows) + 0.9), squeeze=False)
    im = None
    for i, sid in enumerate(rows):
        obs = show(measured[sid])
        if cmap == VSD_CMAP:
            vmin, vmax = float(np.nanpercentile(obs, 2)), float(np.nanpercentile(obs, 99.5))
        else:
            vmax = float(np.nanpercentile(np.abs(obs), 99))
            vmin = -vmax
        panels = [(measured_title, obs, (row_notes or {}).get(sid, ""))]
        for name, maps in columns:
            pred = show(maps[sid])
            panels.append((name, pred, f"r = {spatial_r(obs, pred):.2f}"))
        for j, (name, v, note) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(v, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            if outlines is not None and sid in outlines:
                ax.contour(outlines[sid][r0:r1, c0:c1].astype(float), [0.5], colors="k", linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if note:
                ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=7.5,
                        bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
            if i == 0:
                ax.set_title(name, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(sid.replace("_", " "), fontsize=8)
        fig.colorbar(im, ax=axes[i, -1], fraction=0.046, pad=0.04, label=unit_label)
    w, h = fig.get_size_inches()
    text = "\n".join(textwrap.fill(t, width=int(w * 12)) for t in
                     ([title] if title else []) + ["one colour scale per row (set by the measured map); "
                                                   "r = spatial r against the measured map inside the mask"])
    fig.suptitle(text, fontsize=9.5, y=1 - 0.1 / h, va="top")
    fig.tight_layout()
    n_lines = text.count("\n") + 1                                  # title lines, then two-line column titles
    fig.subplots_adjust(top=1 - (0.1 + 0.17 * n_lines + 0.5) / h, left=max(fig.subplotpars.left, 0.5 / w))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
