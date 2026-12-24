#!/usr/bin/env python3
"""Explanatory figure for the report: what k×k binning does to one measured map (triangle, activation mask).

Writes ``fig_binning.png`` next to this script. Needs ``../cache/trials.npz`` and ``../masks/activation_0.4.npy``.

    scripts/py experiments/hull_revised/report/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STIM, BINS = "black_triangle_contour_0.8", (1, 2, 4)


def binned(img: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    out = np.full(img.shape, np.nan)
    for r in range(0, img.shape[0], k):
        for c in range(0, img.shape[1], k):
            m = mask[r:r + k, c:c + k]
            if m.sum() >= 0.5 * k * k:
                out[r:r + k, c:c + k][m] = img[r:r + k, c:c + k][m].mean()
    return out


def main() -> None:
    z = np.load(HERE.parent / "cache/trials.npz")
    y, stim = z["y"] - 1.0, z["stim"].astype(str)
    mask = np.load(HERE.parent / "masks/activation_0.4.npy").astype(bool)
    trial = y[stim == STIM][0]                                   # one single trial
    mean = np.nanmean(y[stim == STIM], 0)                        # mean of all its trials
    rr, cc = np.nonzero(mask)
    win = (slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3))
    fig, axes = plt.subplots(2, len(BINS), figsize=(3.3 * len(BINS), 4.6))
    for i, (img, name) in enumerate([(trial, "one trial"), (mean, f"mean of {int((stim == STIM).sum())} trials")]):
        v = np.nanpercentile(np.abs(img[mask]), 98)
        for j, k in enumerate(BINS):
            ax = axes[i, j]
            ax.imshow(binned(img, mask, k)[win], cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name}, {k}×{k}" + (" (no binning)" if k == 1 else ""), fontsize=8.5)
    fig.suptitle("Triangle, inside the activation mask: binning averages k×k blocks of pixels (red = response)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_binning.png", dpi=150)
    print(f"wrote {HERE / 'fig_binning.png'}")


if __name__ == "__main__":
    main()
