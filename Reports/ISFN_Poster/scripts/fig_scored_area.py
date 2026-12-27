#!/usr/bin/env python3
"""The scored V1 pixels, closed outline, on the measured mean map of letter D (201118d). Not for the poster.

    scripts/py Reports/ISFN_Poster/scripts/fig_scored_area.py
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from final_common import REPO, folder, load, v1_area
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.plotting_colormaps import register_mapgeog
register_mapgeog(); plt.rcParams.update({"font.family": "Arial", "font.size": 15})
pre = load_agreed()["run_prefix"]; require_agreed(pre); v1 = v1_area(pre); whole = np.load(folder("mean_map", "new-shape", pre) / "fit_pixels.npy")
f = load("mean_map", "new-location-201118d", pre, whole)[0]; y = f["y"][f["cond"] == "letter_D_1@201118d"].mean(0); m = np.full(whole.shape, np.nan); m[whole] = y
big = lambda a: np.kron(a, np.ones((10, 10)))                      # outline follows the pixel edges
n0, n1 = whole.shape; ext = (-.5, n1 - .5, n0 - .5, -.5); xy = [(np.arange(n * 10) + .5) / 10 - .5 for n in (n1, n0)]
fig, ax = plt.subplots(1, 2, figsize=(15, 7.4))
ax[0].imshow(np.where(v1, 2., np.where(whole, 1., 0.)), cmap=matplotlib.colors.ListedColormap(["white", "#d0d0d0", "#7cc6e0"]), vmin=-.5, vmax=2.5, interpolation="nearest", extent=ext)
ax[1].imshow(m, cmap="mapgeog", vmin=np.percentile(y, 1), vmax=np.percentile(m[v1], 99.5), interpolation="nearest", extent=ext)
for a, t in zip(ax, ("Scored pixels", "On a measured map (letter D, 20/11/2018 d)")):
    a.contour(*xy, big(v1.astype(float)), [.5], colors="red", linewidths=2.5); a.set_title(t, weight="bold", pad=10); a.set_xlabel("camera pixels (100 × 100 map)"); a.set_ylabel("camera pixels")
r, c = np.nonzero(v1); out = whole & ~v1; rows = np.arange(n0)[:, None]; top = out & (rows < r.mean()); low = out & ~top
ax[0].text(c.mean(), r.mean(), f"scored: {v1.sum():,} pixels", ha="center", va="center", weight="bold", fontsize=18)
q = np.argwhere(top).mean(0); ax[0].text(q[1], q[0], f"not scored: {top.sum():,}\npast the vertical meridian (probably V2)", ha="center", va="center", fontsize=13)
q = np.argwhere(low).mean(0); ax[0].annotate(f"not scored: {low.sum():,}\npast the horizontal\nmeridian", (q[1], q[0]), (1, 92), ha="left", va="center", fontsize=13, arrowprops=dict(arrowstyle="-", color="#444444"))
fig.tight_layout(w_pad=3); fig.savefig(REPO / "Reports/ISFN_Poster/figures/scored_v1_area.png", dpi=200); print(v1.sum(), whole.sum(), top.sum(), low.sum())
