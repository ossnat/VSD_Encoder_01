#!/usr/bin/env python3
"""Map of per-pixel r across test trials, one column per CNN layer, plus the noise ceiling; shapes and letters rows.

pixel r (trials): at each camera pixel, Pearson r between measured and predicted VSD across all test trials of the run
(shapes: the held-out trials of every leave-stimulus-out fold; letters: the 201118d letter trials). Shown over the fit
mask (noise-ceiling hull inside the Schira area). Noise ceiling: odd- vs even-trial stimulus means (per pixel).
Reads each run's ``maps.npz`` (script 28); nothing is refit.

Example::

  scripts/py scripts/33_plot_pixel_r_maps.py \
    --layers block1_prepool block1 block2_prepool block2 \
    --out experiments/schira_and_reg_revised/present_fig/four_taps_schira_201118/pixel_r_trials_maps.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.paths import project_root

TESTS = (("leave_stimulus_out", "Shapes\n(13 held-out stimuli)"),
         ("leave_all_letters_out_201118d", "Letters\n(6 letters, 201118d)"))


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=repo / "experiments/schira_and_reg_revised")
    ap.add_argument("--model-slug", default="vgg16_imagenet")
    ap.add_argument("--anchor", default="100718a")
    ap.add_argument("--layers", nargs="+", default=["block1_prepool", "block1", "block2_prepool", "block2"])
    ap.add_argument("--vmax", type=float, default=0.6, help="r colour limit (symmetric)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ncol = len(args.layers) + 1
    fig, axes = plt.subplots(len(TESTS), ncol, figsize=(2.3 * ncol + 1.2, 2.5 * len(TESTS) + 0.9), squeeze=False,
                             gridspec_kw=dict(wspace=0.08, hspace=0.3))
    r_cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#d9d9d9")
    nc_cmap = matplotlib.colormaps["Purples"].with_extremes(bad="#d9d9d9")
    for i, (test, label) in enumerate(TESTS):
        for j, layer in enumerate(args.layers + ["noise ceiling"]):
            ax = axes[i, j]
            src = layer if j < len(args.layers) else args.layers[-1]
            d = np.load(args.root / f"{args.model_slug}_{src}__anchor-{args.anchor}" / test / "maps.npz")
            mask = d["fit_mask"]
            key = "pixel_r_trials" if j < len(args.layers) else "noise_ceiling"
            m = np.where(mask, d[key], np.nan)
            v = m[np.isfinite(m)]
            if j < len(args.layers):
                im_r = ax.imshow(m, cmap=r_cmap, vmin=-args.vmax, vmax=args.vmax, interpolation="nearest")
                title = f"{layer}\nmean {v.mean():.3f} · {100 * (v > 0).mean():.0f}% > 0"
            else:
                im_nc = ax.imshow(m, cmap=nc_cmap, vmin=0, vmax=1, interpolation="nearest")
                title = f"noise ceiling\nmean {v.mean():.3f}"
            ax.set_title(title, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[i, 0].set_ylabel(label, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.9, top=1 - 0.75 / fig.get_figheight(), bottom=0.05)
    cax = fig.add_axes([0.915, 0.55, 0.012, 0.3])
    fig.colorbar(im_r, cax=cax).set_label("pixel r across test trials", fontsize=7)
    cax.tick_params(labelsize=6)
    cax = fig.add_axes([0.915, 0.12, 0.012, 0.3])
    fig.colorbar(im_nc, cax=cax).set_label("noise ceiling (odd vs even means)", fontsize=7)
    cax.tick_params(labelsize=6)
    fig.suptitle(f"Per-pixel r between measured and predicted VSD across test trials · {args.model_slug}, anchor "
                 f"{args.anchor} · fit mask ({int(mask.sum())} px), grey = outside", fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
