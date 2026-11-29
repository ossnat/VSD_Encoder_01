#!/usr/bin/env python3
"""Measured (left) vs predicted (right) mean VSD map of every held-out stimulus, over the whole Schira area.

Same layout as the old "fold-mean orig | recon" figure: one row per held-out stimulus, the trial-mean measured map
(anchor-aligned, over the whole imaged chamber) on the left and the prediction of that stimulus's own fold on the right (only the Schira LUT
area inside the chamber), on ONE shared VSD colour scale (so amplitudes compare between rows and columns). Reads the run's ``maps.npz``
(script 28 / end of scripts 20 and 21); nothing is refit.

Writes ``measured_vs_predicted.png`` into the run folder.

Example::

  scripts/py scripts/32_plot_measured_vs_predicted.py \
    --run-dir experiments/schira_and_reg_revised/vgg16_imagenet_block1_prepool__anchor-100718a/leave_stimulus_out
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import Normalize

from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP, register_mapgeog
from src.schira_encoding.report import TITLES


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--vmin", type=float, default=None, help="colour scale (VSD units); default: measured 2nd pct")
    ap.add_argument("--vmax", type=float, default=None, help="default: measured 99.5th pct")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else repo / args.run_dir
    d = np.load(run / "maps.npz")
    prm = yaml.safe_load((run / "params.yaml").read_text())
    per = pd.read_csv(run / "per_stimulus.csv").set_index("stimulus")
    names = [str(n) for n in d["names"]]
    area = d["lut_valid"] & np.isfinite(d["obs_mean"]).all(axis=0)     # Schira area inside the imaged chamber
    obs, pred = d["obs_mean"], d["pred_mean"]
    meas = obs[:, area]
    vmin = args.vmin if args.vmin is not None else float(np.nanpercentile(meas, 2))
    vmax = args.vmax if args.vmax is not None else float(np.nanpercentile(meas, 99.5))
    norm = Normalize(vmin, vmax)
    register_mapgeog()
    cmap = matplotlib.colormaps[VSD_CMAP].with_extremes(bad=matplotlib.colormaps[VSD_CMAP](0.0))

    n = len(names)
    fig, axes = plt.subplots(n, 2, figsize=(5.6, 2.1 * n + 1.0), squeeze=False,
                             gridspec_kw=dict(wspace=0.12, hspace=0.18))
    for k, name in enumerate(names):
        row = per.loc[name] if name in per.index else None
        # measured: the whole imaged chamber (it does not depend on the LUT); predicted: only the Schira area
        for j, img in enumerate((obs[k], np.where(area, pred[k], np.nan))):
            ax = axes[k, j]
            ax.imshow(img, cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_xticks([0, 20, 40, 60, 80]); ax.set_yticks([0, 20, 40, 60, 80])
            ax.tick_params(labelsize=6)
            ax.set_xlabel("x", fontsize=6, labelpad=1)
        lab = name if row is None else (f"{name}\n{int(row.n_trials)} trials, {int(row.n_sessions)} session(s)\n"
                                        f"mean-map r {row.mean_map_r:.2f}")
        axes[k, 0].set_ylabel(lab, fontsize=6.5)
        if k == 0:
            axes[k, 0].set_title("Measured (trial mean)", fontsize=8)
            axes[k, 1].set_title("Predicted (own fold)", fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.84, top=1 - 0.75 / fig.get_figheight(), bottom=0.25 / fig.get_figheight())
    cax = fig.add_axes([0.87, 0.45, 0.025, 0.1])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_label("VSD signal", fontsize=7); cb.ax.tick_params(labelsize=6)
    protocol = {"B": "stimulus"}.get(str(prm.get("protocol")), str(prm.get("protocol", "letters")))
    fig.suptitle(f"{TITLES.get(protocol, protocol).split(':')[0]} · Schira {prm['schira_set']} · anchor "
                 f"{prm['anchor_session']}\n{prm['model_slug']}/{prm['feature_layer']} · measured | predicted · "
                 f"one colour scale", fontsize=8, y=1 - 0.1 / fig.get_figheight(), va="top")
    out = run / "measured_vs_predicted.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Wrote {out}  (scale {vmin:.6g} .. {vmax:.6g})")


if __name__ == "__main__":
    main()
