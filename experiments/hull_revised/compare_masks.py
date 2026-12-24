#!/usr/bin/env python3
"""Experiment: smaller fit masks than the current hull (r >= 0.80). Nothing in the pipeline is changed.

Candidates (all intersected with the lookup-table-valid pixels, i.e. the pixels a readout can use):

  hull 0.80        current fit mask (across-condition split-half r over the 19 stimuli, cleaned convex hull)
  hull 0.85/0.90   same recipe, stricter threshold (built on 20/12 in noise_ceiling_roi/across_condition/rois)
  footprint +8     union of the Schira footprints of the 12 shapes, widened by 8 px (meeting 20/12: 7–8 px margin)
  reliability,     the hull's reliability after removing each stimulus's overall strength (map ≈ g·average map;
   strength out    the remainder's odd/even r across the 19 stimuli), cleaned hull at 0.80
  activation 0.4   data-driven footprint: union over the 12 shapes of the pixels where the shape's own mean response
                   (odd trials, smoothed 1.5 px) is at least 40% of its 99th percentile; largest component, holes filled.
                   No Schira. Built on odd trials so that the coverage below (even trials) is a held-out check.

Per mask (``results/mask_summary.csv``):
  * size; noise ceilings of the four readout scores on the 12 shapes (``compute_metrics``; all trials, no model);
  * coverage: per shape, the fraction of its strong-response pixels (even trials, smoothed, >= 50% of its 99th
    percentile, within the LUT-valid pixels) that lie inside the mask; mean and worst shape.

Figures: ``results/masks_responses.png`` (triangle, circle contour 0.6, vertical bar: mean response with each mask),
``results/masks_overview.png`` (all masks on the mean response of the 12 shapes and on the hull's reliability map).

Needs ``cache/trials.npz`` (``load_trials.py``). Run from the repo root::

    scripts/py experiments/hull_revised/compare_masks.py
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import binary_fill_holes, gaussian_filter, label

from experiments.noise_ceiling_roi.nc_roi_utils import cleaned_hull_from_r_map, half_mean_maps, pixel_correlate_stacks
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root
from src.schira_encoding.lut import SchiraLUT

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
SHAPES = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
          "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
          "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
SHOW = {"black_triangle_contour_0.8": "triangle", "black_circle_contour_0.6": "circle contour 0.6",
        "black_bar_vertical_1": "vertical bar"}
ROIS = "experiments/noise_ceiling_roi/across_condition/rois/global_across_condition_cleaned_hull__win_0035_0046__thr{t}__reg-raw-rigid-201118a-pairs__mask.npy"
LUT = "experiments/schira_and_reg_revised/lut/lut__set-revised_201118__anchor-201118a__vsd-100x100__canvas-210__input-224.npz"
FOOT_PX, ACT_FRAC, SMOOTH = 8, 0.4, 1.5


def smooth(m: np.ndarray) -> np.ndarray:
    f = np.isfinite(m)
    return gaussian_filter(np.nan_to_num(m), SMOOTH) / np.maximum(gaussian_filter(f.astype(float), SMOOTH), 1e-6)


def strength_removed_reliability(y, stim) -> np.ndarray:
    ids = sorted(set(stim))
    odd, even = map(np.stack, zip(*[half_mean_maps(y[stim == s])[:2] for s in ids]))
    avg = np.nanmean((odd + even) / 2, 0)
    fin = np.isfinite(avg) & np.all(np.isfinite(odd), 0) & np.all(np.isfinite(even), 0)
    gain = lambda m: (m[fin] @ avg[fin]) / (avg[fin] @ avg[fin])
    rest = lambda st: np.stack([m - gain(m) * avg for m in st])
    return pixel_correlate_stacks(rest(odd), rest(even))


def activation_mask(maps: dict, valid: np.ndarray, frac: float) -> np.ndarray:
    u = np.zeros(valid.shape, bool)
    for m in maps.values():
        u |= valid & (m >= frac * np.percentile(m[valid], 99))
    lab, _ = label(u)
    biggest = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return binary_fill_holes(biggest) & valid


def main() -> None:
    repo = project_root()
    out = HERE / "results"; out.mkdir(parents=True, exist_ok=True)
    (HERE / "masks").mkdir(exist_ok=True)
    z = np.load(HERE / "cache/trials.npz")
    y, stim = z["y"] - 1.0, z["stim"].astype(str)                     # maps are F/F0: response = map - 1
    valid = SchiraLUT.load(repo / LUT).valid.astype(bool)

    spec = importlib.util.spec_from_file_location("s39", repo / "scripts/39_model_comparison.py")
    s39 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s39)
    cfg = s39._yaml(repo / "configs/schira_encoding/default.yaml")
    feet = s39.footprints_for(SHAPES, cfg, repo, np.ones(valid.shape, bool), FOOT_PX)

    sh = np.isin(stim, SHAPES)
    odd_maps = {s: smooth(np.nanmean(y[stim == s][1::2], 0)) for s in SHAPES}
    even_maps = {s: smooth(np.nanmean(y[stim == s][0::2], 0)) for s in SHAPES}
    rd = strength_removed_reliability(y, stim)

    masks = {
        "hull 0.80 (current)": np.load(repo / ROIS.format(t="0.80")).astype(bool),
        "hull 0.85": np.load(repo / ROIS.format(t="0.85")).astype(bool),
        "hull 0.90": np.load(repo / ROIS.format(t="0.90")).astype(bool),
        f"Schira footprint +{FOOT_PX} px": np.any(np.stack([v.reshape(valid.shape) for v in feet.values()]), 0),
        "reliability, strength out": cleaned_hull_from_r_map(rd, threshold=0.80, min_component_pixels=50,
                                                             keep_top_n=2)["mask_clean"].astype(bool),
        f"activation {ACT_FRAC:.1f} (odd trials)": activation_mask(odd_maps, valid, ACT_FRAC),
    }
    full = {k: v.copy() for k, v in masks.items()}
    masks = {k: v & valid for k, v in masks.items()}
    for k, m in masks.items():
        np.save(HERE / "masks" / (k.split(" (")[0].replace(" ", "_").replace(",", "").replace("+", "plus") + ".npy"), m)

    strong = {s: valid & (m >= 0.5 * np.percentile(m[valid], 99)) for s, m in even_maps.items()}
    finite = np.all(np.isfinite(y[sh]), 0)
    rows = []
    for k, m in masks.items():
        px = m & finite
        res = compute_metrics(y[sh][:, px], y[sh][:, px], stim[sh])["summary"]
        cov = {s: (m & strong[s]).sum() / max(strong[s].sum(), 1) for s in SHAPES}
        rows.append({"mask": k, "pixels (full)": int(full[k].sum()), "pixels (∩ LUT)": int(m.sum()),
                     "ceiling pixel r (trials)": res["pixel_r_trials_ceiling"],
                     "ceiling trial r": res["trial_r_ceiling"], "ceiling mean-map r": res["mean_map_r_ceiling"],
                     "ceiling pixel r (stimuli)": res["pixel_r_stimuli_ceiling"],
                     "coverage mean": np.mean(list(cov.values())), "coverage worst": min(cov.values()),
                     "worst shape": min(cov, key=cov.get),
                     **{f"coverage {v}": cov[s] for s, v in SHOW.items()}})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "mask_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_columns", 20):
        print(tab.drop(columns=[c for c in tab if c.startswith("coverage ") and c not in ("coverage mean", "coverage worst")]))

    # ---- responses of three shapes with each mask
    rr, cc = np.nonzero(valid)
    win = (slice(max(rr.min() - 4, 0), rr.max() + 5), slice(max(cc.min() - 4, 0), cc.max() + 5))
    fig, axes = plt.subplots(len(SHOW), len(masks), figsize=(2.75 * len(masks), 2.9 * len(SHOW) + 0.8))
    for i, (s, name) in enumerate(SHOW.items()):
        m = smooth(np.nanmean(y[stim == s], 0))
        v = np.percentile(np.abs(m[valid]), 99)
        for j, (k, mk) in enumerate(masks.items()):
            ax = axes[i, j]
            ax.imshow(np.where(valid, m, np.nan)[win], cmap="RdBu_r", vmin=-v, vmax=v)
            ax.contour(valid[win].astype(float), [0.5], colors="#9a9a9a", linewidths=0.6, linestyles=":")
            ax.contour(mk[win].astype(float), [0.5], colors="k", linewidths=1.4)
            ax.contour(feet[s].reshape(valid.shape)[win].astype(float), [0.5], colors="#30a14e", linewidths=0.8,
                       linestyles="--")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                r = tab.iloc[j]
                ax.set_title(f"{k}\n{r['pixels (∩ LUT)']} px · ceiling pixel r {r['ceiling pixel r (trials)']:.2f}",
                             fontsize=8)
            ax.text(0.02, 0.03, f"covers {tab.iloc[j][f'coverage {name}']:.0%}", transform=ax.transAxes,
                    fontsize=7.5, color="k", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle("Mean response (all trials, smoothed 1.5 px; red = response) · black = mask · green dashed = the "
                 "shape's own Schira footprint +8 px · dotted grey = pixels the model can use (LUT) · "
                 "'covers' = share of the shape's strong response (even trials) inside the mask", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "masks_responses.png", dpi=130)
    plt.close(fig)

    # ---- overview: all masks on the mean response and on the hull reliability map
    hull_r = np.load(repo / ROIS.replace("global_across_condition_cleaned_hull", "across_condition_r_map")
                     .replace("__thr{t}", "").replace("__mask", ""))
    avg = smooth(np.nanmean(np.stack([np.nanmean(y[stim == s], 0) for s in SHAPES]), 0))
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, img, t, kw in [(axes[0], np.where(valid, avg, np.nan), "mean response of the 12 shapes",
                            dict(cmap="RdBu_r", vmin=-np.percentile(abs(avg[valid]), 99), vmax=np.percentile(abs(avg[valid]), 99))),
                           (axes[1], hull_r, "hull reliability (across-condition r, 19 stimuli)", dict(cmap="viridis", vmin=0, vmax=1))]:
        ax.imshow(img, **kw)
        for c, (k, mk) in zip(cols, full.items()):
            ax.contour(mk.astype(float), [0.5], colors=c, linewidths=1.4)
        ax.contour(valid.astype(float), [0.5], colors="#9a9a9a", linewidths=0.6, linestyles=":")
        ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    axes[1].legend([plt.Line2D([], [], color=c) for c in cols[:len(full)]], list(full), fontsize=7,
                   loc="lower left", framealpha=0.8)
    fig.suptitle("Candidate fit masks (before ∩ LUT); dotted grey = pixels the model can use", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "masks_overview.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
