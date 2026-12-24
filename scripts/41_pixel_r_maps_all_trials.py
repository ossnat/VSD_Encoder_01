#!/usr/bin/env python3
"""Per-pixel r map of every model (one row, one column per model).

``--measure stimuli``: r across the 12 shape means, mean map M removed from both, last column the split-half
reliability of the data; writes ``pixel_r_stimuli/pixel_r_stimuli.png``. Default ``--measure trials``:

Pixel r (trials): at each pixel, Pearson r between the measured values and the predicted values across all test
trials (every trial is held out in its own fold). Predictions use the fair intercept (script 39, "mean map added"),
so the average-map baseline can be added as a column (``--with-average``; it cannot vary between stimuli). The outline is where the stimuli land: the union of the Schira
footprints of the stimuli (same footprints as script 39).

Writes ``pixel_r_all_trials.png`` into ``--out``.
"""
from __future__ import annotations

import argparse
import importlib.util
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import _r_rows, compute_metrics
from src.paths import project_root
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config

RUNS = {"shared weights\n(C)": "global",
        "shared weights + gain\n(C+V)": "gain",
        "pixel-wise weights\n(V·C)": "local",
        "full linear map\n(V·C·H·W)": "flattened"}  # factorized: off until refit (worklog 2026-11-29, item 9)
STIM = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
        "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
        "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", choices=("trials", "stimuli"), default="trials",
                    help="trials: r across all test trials; stimuli: r across the 12 shape means (M removed)")
    add_run_set_arg(ap)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--with-average", action="store_true", help="trials: add the average-map baseline column")
    args = ap.parse_args()
    out = args.out or out_dir(repo, args.run_set, f"pixel_r_{'all_trials' if args.measure == 'trials' else 'stimuli'}")
    out = out if out.is_absolute() else repo / out
    out.mkdir(parents=True, exist_ok=True)

    runs = {k: run_dir(repo, args.run_set, v) for k, v in RUNS.items()}
    px = np.load(next(iter(runs.values())) / "fit_pixels.npy")
    y, stim, m_trial, preds, _, _ = fair_predictions(runs, run_dir(repo, args.run_set, "mean_map"), STIM)

    spec = importlib.util.spec_from_file_location("s39", repo / "scripts/39_model_comparison.py")
    s39 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s39)
    feet = s39.footprints_for(STIM, s39._yaml(set_config(repo, args.run_set)), repo, px, 6)
    union = np.zeros(px.shape, bool)
    union[px] = np.any(np.stack(list(feet.values())), 0)

    if args.measure == "trials":
        # the average-map baseline's fair prediction is M itself (the training mean map of each fold)
        cols = [(k, compute_metrics(y, preds[k][0], stim)["pixels"]["pixel_r_trials"]) for k in runs]
        if args.with_average:
            cols.append(("average map\n(no image)", compute_metrics(y, m_trial, stim)["pixels"]["pixel_r_trials"]))
        lim, name = 0.6, "pixel_r_all_trials.png"
        title = ("Pixel r (trials): per pixel, measured vs predicted across all 1307 held-out test trials of the 12 "
                 "shapes · black outline = where the stimuli land (union of their Schira footprints)")
    else:
        obs = np.stack([(y - m_trial)[stim == s].mean(0) for s in STIM])           # (12, V)
        cols = [(k, _r_rows(obs.T, np.stack([preds[k][1][stim == s].mean(0) for s in STIM]).T)) for k in runs]
        half = [np.stack([(y - m_trial)[stim == s][i::2].mean(0) for s in STIM]) for i in (0, 1)]
        cols.append(("data reliability\n(even vs odd trials)", _r_rows(half[0].T, half[1].T)))
        lim, name = 1.0, "pixel_r_stimuli.png"
        title = ("Pixel r across the 12 held-out shapes: per pixel, r between the 12 measured shape means and the 12 "
                 "predicted ones (training mean map M removed from both; r > 0.58 is p < 0.05 for one pixel) · "
                 "last column: the same r between even- and odd-trial means of the data · "
                 "black outline = union of the stimuli's Schira footprints")

    rr, cc = np.nonzero(px)
    win = (slice(max(rr.min() - 3, 0), rr.max() + 4), slice(max(cc.min() - 3, 0), cc.max() + 4))
    fig, axes = plt.subplots(1, len(cols), figsize=(2.6 * len(cols) + 1.0, 3.4), squeeze=False)
    for j, (lab, r) in enumerate(cols):
        m = np.full(px.shape, np.nan); m[px] = r
        ax = axes[0, j]
        im = ax.imshow(m[win], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.contour(union[win].astype(float), [0.5], colors="k", linewidths=0.8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=9)
        note = f"mean {np.nanmean(r):.2f} · in outline {np.nanmean(m[union]):.2f}"
        if args.measure == "stimuli":
            note += f"\nr > 0.58 in outline: {np.mean(m[union] > 0.576):.0%}"
        ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=7.5,
                bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
    fig.colorbar(im, ax=axes[0, -1], fraction=0.046, pad=0.04, label="Pearson r")
    w = fig.get_size_inches()[0]
    fig.suptitle(textwrap.fill(title, int(w * 13)), fontsize=9.5, y=0.98, va="top")
    fig.tight_layout()
    fig.subplots_adjust(top=0.72)
    fig.savefig(out / name, dpi=140)
    print(f"wrote {out / name}")

if __name__ == "__main__":
    main()
