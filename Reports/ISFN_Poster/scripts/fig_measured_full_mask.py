#!/usr/bin/env python3
"""Measured mean maps (movement-corrected) over the whole fit mask, with the edge of the area the models predict.

The orange line is the vertical meridian of the Schira map (x = 0): above it the V1 map has no stimulus position.
    scripts/py Reports/ISFN_Poster/scripts/fig_measured_full_mask.py
"""
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from src.paths import project_root, resolve_data_path
from src.plotting_colormaps import register_mapgeog
from src.schira_encoding.io import load_session_transform, load_target_map
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.targets import warp_target_to_anchor
from src.stimuli.identity import attach_stimulus_ids

register_mapgeog(); repo = project_root()
mask = np.load(repo / "experiments/noise_ceiling_roi/rois/global_noise_ceiling_hull__cleaned_thr0.80__movefix-2026-12-25__mask.npy").astype(bool)
valid = SchiraLUT.load(glob.glob(str(repo / "experiments/schira_and_reg_revised/lut/lut__set-revised_201118__anchor-201118a*224.npz"))[0]).valid
p = attach_stimulus_ids(pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", repo)), "contrast")
reg = resolve_data_path("Data/VSD_Encoder_01/session_register/RAW_201118a", repo)

def mean_map(stim, session):
    g = p[(p.stimulus_id == stim) & ((p.date.astype(str) == session) if session else True)]; Y = []
    for s, h in g.groupby(g.date.astype(str)):
        t = load_session_transform(session=s, anchor_session="201118a", monkey="gandalf", register_root=reg)
        Y += [warp_target_to_anchor(load_target_map(resolve_data_path(q, repo), (100, 100)), t) for q in h.nc_path]
    return (np.nanmean(Y, 0) - 1) * 1e3, len(Y)

cols = [("triangle", "triangle_contour_0.8", None), ("vertical bar", "bar_vertical_1", None), ("horizontal bar", "bar_horizontal_1", None)]
rows = [cols + [("circle 0.6", "circle_contour_0.6", None)]] + [[(f"{c}  {s}", f"letter_{c}_1", s) for c in "ADFN"] for s in ("201118d", "201118a")]
rr, cc = np.nonzero(mask); box = slice(max(rr.min() - 2, 0), rr.max() + 3), slice(cc.min() - 2, cc.max() + 3)
fig, ax = plt.subplots(3, 4, figsize=(12.5, 9.2))
for i, r in enumerate(rows):
    for a, (name, stim, s) in zip(ax[i], r):
        m, n = mean_map(stim, s); m = np.where(mask, m, np.nan); lo, hi = np.nanpercentile(m, [1, 99.5])
        a.imshow(m[box], cmap="mapgeog", vmin=lo, vmax=hi, interpolation="nearest"); a.contour(valid[box].astype(float), [.5], colors="orange", linewidths=2)
        a.set_title(f"{name}  ({n} trials)", fontsize=13); a.axis("off")
fig.tight_layout(); fig.savefig(repo / "Reports/ISFN_Poster/figures/measured_maps__full_mask.png", dpi=130)
