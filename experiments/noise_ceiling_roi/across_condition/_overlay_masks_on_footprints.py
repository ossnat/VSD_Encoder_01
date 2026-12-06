#!/usr/bin/env python3
"""Candidate fit masks overlaid on each shape stimulus's measured map and Schira footprint (registered data).

Reads the measured mean maps, footprints (Schira-mapped stimulus + 6 px) and Schira area from one encoding run's
``maps.npz`` (no refit), and the masks from ``rois/``. Writes one figure and a csv: for each stimulus and mask, the
fraction of the footprint (inside the Schira area) that the mask keeps.

  scripts/py experiments/noise_ceiling_roi/across_condition/_overlay_masks_on_footprints.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP, register_mapgeog

RUN = "experiments/schira_and_reg_revised/vgg16_imagenet_block2__anchor-100718a/leave_stimulus_out__reg-raw-rigid"
ROIS = "experiments/noise_ceiling_roi/across_condition/rois"
HULL = "global_across_condition_{v}_hull__win_0035_0046__thr{t}__reg-raw-rigid-pairs__mask.npy"
MASKS = [  # label, path, colour, linestyle
    ("in use (August, plain, r≥0.90, unregistered)", "experiments/noise_ceiling_roi/rois/global_noise_ceiling_hull__mask.npy",
     "#ff2bd6", "-"),
    ("cleaned r≥0.80, registered", f"{ROIS}/{HULL.format(v='cleaned', t='0.80')}", "#32d74b", "-"),
    ("cleaned r≥0.90, registered", f"{ROIS}/{HULL.format(v='cleaned', t='0.90')}", "#0a84ff", "--"),
    ("plain r≥0.90, registered", f"{ROIS}/{HULL.format(v='naive', t='0.90')}", "#ff9f0a", ":"),
]
OUT = Path("experiments/noise_ceiling_roi/across_condition/figures/registered/footprints")


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=RUN, help="encoding run dir with maps.npz")
    ap.add_argument("--name", default="reg-raw-rigid", help="output name suffix")
    ap.add_argument("--subtitle", default="new registration, 100718a camera")
    args = ap.parse_args()
    d = np.load(repo / args.run / "maps.npz")
    names = [str(n) for n in d["names"]]
    area = d["lut_valid"].astype(bool)
    masks = [(lab, np.load(repo / p).astype(bool), c, ls) for lab, p, c, ls in MASKS]

    rows = []
    for k, name in enumerate(names):
        fp = d["footprint"][k] & area
        row = {"stimulus": name, "footprint_px": int(fp.sum())}
        for lab, m, _, _ in masks:
            row[lab] = round(float((fp & m).sum() / max(fp.sum(), 1)), 3)
        rows.append(row)
    table = pd.DataFrame(rows)
    mean = {"stimulus": "MEAN", "footprint_px": int(table.footprint_px.mean()),
            **{lab: round(float(table[lab].mean()), 3) for lab, *_ in masks}}
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    sizes = {lab: int(m.sum()) for lab, m, *_ in masks}

    register_mapgeog()
    cmap = matplotlib.colormaps[VSD_CMAP].with_extremes(bad="#d9d9d9")
    ncol = 5
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.6 * nrow + 1.2), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, name in enumerate(names):
        ax = axes.ravel()[k]
        obs = d["obs_mean"][k]
        v = obs[area & np.isfinite(obs)]
        ax.imshow(obs, cmap=cmap, norm=Normalize(*np.nanpercentile(v, [2, 99.5])), interpolation="nearest")
        ax.contourf(d["footprint"][k], [0.5, 1.5], colors="k", alpha=0.18)
        ax.contour(d["footprint"][k], [0.5], colors="k", linewidths=1.0)
        ax.contour(area, [0.5], colors="#8e8e93", linewidths=0.6, linestyles="-.")
        for _, m, c, ls in masks:
            ax.contour(m, [0.5], colors=c, linewidths=1.3, linestyles=ls)
        r = table.iloc[k]
        ax.set_title(f"{name}\nfootprint kept: " + " / ".join(f"{100 * r[lab]:.0f}%" for lab, *_ in masks),
                     fontsize=7.5)
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=1.6) for _, _, c, ls in masks]
    handles += [plt.Line2D([], [], color="k", lw=1.0), plt.Line2D([], [], color="#8e8e93", ls="-.", lw=0.8)]
    labels = [f"{lab}: {sizes[lab]} px" for lab, *_ in masks] + ["stimulus footprint (Schira, +6 px), shaded",
                                                                 "Schira area"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Candidate fit masks on each stimulus's measured mean map ({args.subtitle})\n"
                 "title: % of the footprint (inside the Schira area) each mask keeps, in legend order",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=2.2)
    out = repo / OUT
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"masks_on_footprints__{args.name}.png", dpi=130)
    table.to_csv(out / f"masks_on_footprints__{args.name}.csv", index=False)
    print(table.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
