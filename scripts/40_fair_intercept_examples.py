#!/usr/bin/env python3
"""Before / after examples of the fair-intercept correction used by script 39 (no refit, predictions only).

For a few held-out stimuli (each from its own fold) writes into ``--out``:
  * ``before_after__mapgeog.png``: measured mean map, the fold's training mean map M, then for global and gain
    the mean prediction before (as fitted) and after the correction ``yhat - mean_train(yhat) + M``, and local
    (already centred per pixel, so unchanged). Values (F/F0 - 1) x 1e4, one mapgeog scale per row from the measured map.
  * ``correction__RdBu_r.png``: what was swapped in, per model: its own training-average prediction
    ``mean_train(yhat)`` and the correction added to every test prediction ``M - mean_train(yhat)``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.maps_figure import spatial_r
from src.evaluation.model_comparison import load_run_folds
from src.paths import project_root
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config
from src.plotting_colormaps import VSD_CMAP, register_mapgeog

RUNS = {"global ridge": "global", "global + pixel gain": "gain", "local ridge": "local"}   # readouts of --run-set
STIM = ["black_bar_vertical_1", "black_triangle_contour_0.8", "black_circle_contour_0.6", "white_filled_circle_0.8"]


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stimuli", nargs="+", default=STIM)
    add_run_set_arg(ap)
    ap.add_argument("--out", type=Path, default=None, help="default: experiments/Model_Comparison/<run set>/explained")
    args = ap.parse_args()
    out = args.out or out_dir(repo, args.run_set, "explained")
    out = out if out.is_absolute() else repo / out
    out.mkdir(parents=True, exist_ok=True)
    px = np.load(run_dir(repo, args.run_set, RUNS["global ridge"]) / "fit_pixels.npy")
    rr, cc = np.nonzero(px)
    win = (slice(max(rr.min() - 3, 0), rr.max() + 4), slice(max(cc.min() - 3, 0), cc.max() + 4))

    def img(v):
        m = np.full(px.shape, np.nan)
        m[px] = v
        return m[win]

    folds = {k: load_run_folds(run_dir(repo, args.run_set, r), args.stimuli) for k, r in RUNS.items()}
    register_mapgeog()
    cm = plt.get_cmap(VSD_CMAP).with_extremes(bad=plt.get_cmap(VSD_CMAP)(0.0))

    # Figure 1: before / after
    cols = ["measured\n(mean of test trials)", "training mean map M\n(added to every model)",
            "global ridge\nBEFORE", "global ridge\nAFTER", "global + pixel gain\nBEFORE",
            "global + pixel gain\nAFTER", "local ridge\n(unchanged)"]
    fig, axes = plt.subplots(len(args.stimuli), len(cols), figsize=(2.05 * len(cols) + 0.8, 1.9 * len(args.stimuli) + 1.3),
                             squeeze=False)
    for i, s in enumerate(args.stimuli):
        f0 = folds["global ridge"][s]
        meas, M = f0["y"].mean(0), f0["y_train_mean"]
        panels = [(meas, ""), (M, "")]
        for k in ("global ridge", "global + pixel gain"):
            f = folds[k][s]
            before = f["yhat"].mean(0)
            after = before - f["yhat_train_mean"] + M
            panels += [(before, None), (after, None)]
        panels.append((folds["local ridge"][s]["yhat"].mean(0), None))
        obs = (img(meas) - 1) * 1e4
        vmin, vmax = np.nanpercentile(obs, 2), np.nanpercentile(obs, 99.5)
        for j, (v, note) in enumerate(panels):
            ax = axes[i, j]
            shown = (img(v) - 1) * 1e4
            im = ax.imshow(shown, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if note is None:
                ax.text(0.03, 0.04, f"r = {spatial_r(obs, shown):.2f}", transform=ax.transAxes, fontsize=7.5,
                        bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
            if i == 0:
                ax.set_title(cols[j], fontsize=8.5)
            if j == 0:
                ax.set_ylabel(s.replace("_", " "), fontsize=8)
        fig.colorbar(im, ax=axes[i, -1], fraction=0.046, pad=0.04, label="(F/F0 − 1) × 1e4")
    fig.suptitle("Fair intercept, before and after (no refit, weights unchanged): AFTER = BEFORE − the model's own "
                 "training-average prediction + M\nglobal changes most (one intercept → the map M underneath); "
                 "gain changes slightly; local is already centred per pixel, so unchanged · "
                 "r = spatial r vs measured", fontsize=9.5, y=0.995, va="top")
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.95 / fig.get_size_inches()[1])
    fig.savefig(out / "before_after__mapgeog.png", dpi=130)
    plt.close(fig)

    # Figure 2: the correction itself
    cols2 = ["training mean map M"]
    for k in ("global ridge", "global + pixel gain", "local ridge"):
        cols2 += [f"{k}:\nits training-average\nprediction", f"{k}:\ncorrection added\n(M − that)"]
    fig, axes = plt.subplots(len(args.stimuli), len(cols2), figsize=(2.0 * len(cols2) + 1.2, 1.9 * len(args.stimuli) + 1.5),
                             squeeze=False)
    for i, s in enumerate(args.stimuli):
        M = folds["global ridge"][s]["y_train_mean"]
        mM = (img(M) - 1) * 1e4
        vmin, vmax = np.nanpercentile(mM, 2), np.nanpercentile(mM, 99.5)
        corr = [M - folds[k][s].get("yhat_train_mean", M) if folds[k][s]["yhat_train_mean"] is not None
                else np.zeros_like(M) for k in ("global ridge", "global + pixel gain", "local ridge")]
        cl = max(np.nanmax(np.abs(c)) for c in corr) * 1e4 or 1.0
        j = 0
        ax = axes[i, j]; im1 = ax.imshow(mM, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
        for k, c in zip(("global ridge", "global + pixel gain", "local ridge"), corr):
            own = M - c
            j += 1; im1 = axes[i, j].imshow((img(own) - 1) * 1e4, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            j += 1; im2 = axes[i, j].imshow(img(c) * 1e4, cmap="RdBu_r", vmin=-cl, vmax=cl, interpolation="nearest")
            axes[i, j].text(0.03, 0.04, f"max |·| = {np.nanmax(np.abs(c)) * 1e4:.2f}", transform=axes[i, j].transAxes,
                            fontsize=7, bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
        for jj in range(len(cols2)):
            axes[i, jj].set_xticks([]); axes[i, jj].set_yticks([])
            if i == 0:
                axes[i, jj].set_title(cols2[jj], fontsize=8)
        axes[i, 0].set_ylabel(f"fold: {s.replace('_', ' ')}\nheld out", fontsize=8)
        fig.colorbar(im1, ax=axes[i, 0], fraction=0.046, pad=0.04, label="(F/F0 − 1) × 1e4")
        fig.colorbar(im2, ax=axes[i, -1], fraction=0.046, pad=0.04, label="correction × 1e4")
    fig.suptitle("What the correction swaps in, per fold: each model's own training-average prediction is replaced by "
                 "the measured training mean map M\n(the correction M − own average is added to every test prediction "
                 "of that fold; local: exactly 0)", fontsize=9.5, y=0.995, va="top")
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 1.1 / fig.get_size_inches()[1])
    fig.savefig(out / "correction__RdBu_r.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
