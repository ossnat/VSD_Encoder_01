#!/usr/bin/env python3
"""Experiment: score the readouts (C+1, gain, full linear map, pixel-wise; and the average-map baseline) after k×k
spatial binning, k = 1 (no binning), 2, 3, 4. Runs not there yet (e.g. gain on the activation mask) are skipped.

Binning is done at scoring time only (meeting 20/12: "4×4 spatial binning for the correlation checks"); nothing is
refitted. For each fit mask the fair-intercept predictions and the measured held-out trials are put back on the
100×100 grid, and both are averaged within non-overlapping k×k blocks (grid aligned at pixel 0,0). A block is kept
if at least half of its pixels are fit pixels; it is the mean over those pixels. The four r's and their noise
ceilings (``compute_metrics``) are then computed on the blocks.

Masks: the current hull (r >= 0.80, runs ``*__shapes-no1.9-trainmean`` / ``mean_map__shapes-no1.9``) and the
activation mask (``../masks/activation_0.4.npy``, runs ``*__shapes-no1.9-actmask``).

Writes ``results/bin_scores.csv``, ``results/bin_scores.png`` and ``results/pixel_r_maps.png`` (1×1 and 4×4).

    scripts/py experiments/hull_revised/binning/bin_scores.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root

_spec = importlib.util.spec_from_file_location("s43", project_root() / "scripts/43_category_balanced_scores.py")
s43 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s43)
GROUPS = ["points", "circles", "triangle", "vertical bar", "horizontal bar"]   # script 43, 5 groups
BAL = ["trial_r", "mean_map_r", "trial_r_ceiling", "mean_map_r_ceiling"]

HERE = Path(__file__).resolve().parent
D = "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
# run of each readout on each mask; the average-map run (last) gives the fair intercept and the baseline
MASKS = {"hull 0.80 (current)": {"C+1": "global__shapes-no1.9-trainmean", "gain": "gain__shapes-no1.9",
                                 "full linear map": "flattened__shapes-no1.9", "pixel-wise": "local__shapes-no1.9",
                                 "average map": "mean_map__shapes-no1.9"},
         "activation mask": {"C+1": "global__shapes-no1.9-actmask", "gain": "gain__shapes-no1.9-actmask",
                             "full linear map": "flattened__shapes-no1.9-actmask",
                             "pixel-wise": "local__shapes-no1.9-actmask",
                             "average map": "mean_map__shapes-no1.9-actmask"}}
MAP_READOUTS = ("C+1", "gain", "full linear map")          # per-bin pixel-r maps for these
SHAPES = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
          "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
          "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
BINS = (1, 2, 3, 4)
KEYS = {"pixel_r_trials": "pixel r (trials)", "trial_r": "trial spatial r", "mean_map_r": "mean-map r",
        "pixel_r_stimuli": "pixel r (stimuli)"}


def bin_matrix(px: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(n_fit_px, n_blocks) averaging matrix and the block id (row-major over the k-grid) of each kept block."""
    h, w = px.shape
    rr, cc = np.nonzero(px)                                   # fit-pixel order = np.nonzero order (row-major)
    block = (rr // k) * ((w + k - 1) // k) + cc // k
    ids, inv, counts = np.unique(block, return_inverse=True, return_counts=True)
    keep = counts >= 0.5 * k * k
    a = np.zeros((rr.size, keep.sum()))
    col = np.cumsum(keep) - 1
    sel = keep[inv]
    a[np.flatnonzero(sel), col[inv[sel]]] = 1.0
    a /= a.sum(0, keepdims=True)
    return a, ids[keep]


def unit_map(px, ids, k, vals):
    w = (px.shape[1] + k - 1) // k
    m = np.full(px.shape, np.nan)
    for j, b in enumerate(ids):
        r0, c0 = divmod(int(b), w)
        blk = px[r0 * k:(r0 + 1) * k, c0 * k:(c0 + 1) * k]
        m[r0 * k:(r0 + 1) * k, c0 * k:(c0 + 1) * k][blk] = vals[j]
    return m


def main() -> None:
    repo = project_root()
    out = HERE / "results"; out.mkdir(parents=True, exist_ok=True)
    rows, maps = [], {}
    for mask, runs in MASKS.items():
        mm = repo / D / runs["average map"]
        have = {r: repo / D / v for r, v in runs.items() if r != "average map" and (repo / D / v / "summary.json").is_file()}
        print(f"{mask}: {', '.join(have)}; missing: {', '.join(set(runs) - set(have) - {'average map'}) or 'none'}")
        px = np.load(mm / "fit_pixels.npy").astype(bool)
        y, stim, m_trial, preds, _, _ = fair_predictions(have, mm, SHAPES)
        for k in BINS:
            a, ids = bin_matrix(px, k)
            yb = y @ a
            for model, yh in [*((r, preds[r][0]) for r in have), ("average map", m_trial)]:
                res = compute_metrics(yb, yh @ a, stim)
                s = res["summary"]
                per = res["per_stimulus"].set_index("stimulus")[BAL].copy()
                per["group"] = [s43.GROUP.get(x, s43.DEFAULT_GROUP) for x in per.index]
                grp = per.groupby("group")[BAL].mean().reindex(GROUPS)
                rows.append({"mask": mask, "bin": f"{k}×{k}", "k": k, "n_units": a.shape[1], "model": model,
                             **{key: s[key] for key in KEYS}, **{f"{key}_ceiling": s[f"{key}_ceiling"] for key in KEYS},
                             **{f"{b}_balanced": grp[b].mean() for b in BAL},
                             **{f"mean_map_r [{g}]": grp.loc[g, "mean_map_r"] for g in GROUPS},
                             **{f"trial_r [{g}]": grp.loc[g, "trial_r"] for g in GROUPS}})
                if model in MAP_READOUTS:
                    maps[(mask, model, k)] = unit_map(px, ids, k, res["pixels"]["pixel_r_trials"])
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "bin_scores.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_columns", 20):
        ceil = tab.drop_duplicates(["mask", "k"])[["mask", "bin", "n_units", *[f"{x}_ceiling" for x in KEYS]]]
        print("noise ceilings:\n" + ceil.to_string(index=False))
        for key in [*KEYS, "trial_r_balanced", "mean_map_r_balanced"]:
            print(f"\n{key}:\n" + tab.pivot_table(index=["mask", "model"], columns="bin", values=key, sort=False)
                  .round(3).to_string())

    # ---- scores and ceilings vs bin size
    models = list(dict.fromkeys(tab.model))
    cols = dict(zip(models, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    styles = {"hull 0.80 (current)": "-", "activation mask": "--"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (key, name) in zip(axes, KEYS.items()):
        for mask, ls in styles.items():
            t = tab[(tab["mask"] == mask)].drop_duplicates("k")
            ax.plot(t.k, t[f"{key}_ceiling"], ls, color="k", lw=2, alpha=0.35)
            for mdl in models:
                t = tab[(tab["mask"] == mask) & (tab.model == mdl)]
                if len(t):
                    ax.plot(t.k, t[key], ls, color=cols[mdl], marker="o", ms=3)
        ax.set_xticks(BINS); ax.set_xticklabels([f"{k}×{k}" for k in BINS])
        ax.set_title(name, fontsize=9); ax.grid(color="#e5e5e5", lw=0.6); ax.axhline(0, color="k", lw=0.5)
    handles = [plt.Line2D([], [], color=cols[m], marker="o", ms=3) for m in models] + \
              [plt.Line2D([], [], color="k", alpha=0.35, lw=2)] + [plt.Line2D([], [], color="k", ls=l) for l in styles.values()]
    axes[0].legend(handles, models + ["noise ceiling"] + list(styles), fontsize=6.5, frameon=False)
    fig.suptitle("Readouts, fair intercept, held-out trials of the 12 shapes, scored after k×k binning (no refit); "
                 "solid = fitted and scored on the current hull, dashed = on the activation mask", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "bin_scores.png", dpi=130); plt.close(fig)

    # ---- category-balanced scores (5 groups) vs bin size
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, name in [(axes[0], "trial_r", "trial spatial r, 5 groups balanced"),
                          (axes[1], "mean_map_r", "mean-map r, 5 groups balanced")]:
        for mask, ls in styles.items():
            t = tab[(tab["mask"] == mask)].drop_duplicates("k")
            ax.plot(t.k, t[f"{key}_ceiling_balanced"], ls, color="k", lw=2, alpha=0.35)
            for mdl in models:
                t = tab[(tab["mask"] == mask) & (tab.model == mdl)]
                if len(t):
                    ax.plot(t.k, t[f"{key}_balanced"], ls, color=cols[mdl], marker="o", ms=3)
        ax.set_xticks(BINS); ax.set_xticklabels([f"{k}×{k}" for k in BINS])
        ax.set_title(name, fontsize=9); ax.grid(color="#e5e5e5", lw=0.6)
    axes[0].legend(handles, models + ["noise ceiling"] + list(styles), fontsize=6.5, frameon=False)
    fig.suptitle("Mean over 5 shape groups (points, circles, triangle, vertical bar, horizontal bar); "
                 "solid = current hull, dashed = activation mask", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "bin_scores_balanced.png", dpi=130); plt.close(fig)

    # ---- per-unit pixel r (trials) maps, 1×1 and 4×4
    keys = [(m, r) for m in MASKS for r in MAP_READOUTS if (m, r, 1) in maps]
    px_all = np.any(np.stack([~np.isnan(v) for v in maps.values()]), 0)
    rr, cc = np.nonzero(px_all)
    win = (slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3))
    fig, axes = plt.subplots(len(keys), 2, figsize=(7, 2.5 * len(keys)), squeeze=False)
    for i, (mask, r) in enumerate(keys):
        for j, k in enumerate((1, 4)):
            ax = axes[i, j]
            im = ax.imshow(maps[(mask, r, k)][win], cmap="viridis", vmin=-0.1, vmax=0.6)
            t = tab[(tab["mask"] == mask) & (tab.k == k) & (tab.model == r)].iloc[0]
            ax.set_title(f"{r}, {mask}, {k}×{k}\nmean {t.pixel_r_trials:.2f} (ceiling {t.pixel_r_trials_ceiling:.2f})",
                         fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.03)
    fig.suptitle("Pixel r across held-out trials, per unit (pixel or block)", fontsize=9)
    fig.savefig(out / "pixel_r_maps.png", dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
