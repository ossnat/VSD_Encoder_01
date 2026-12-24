#!/usr/bin/env python3
"""C+1 (global readout) fitted on the current hull vs on the activation mask: same 12 shapes, same settings.

Both runs are scored with the fair intercept (``fair_predictions``: each needs the average-map run on its own pixels)
and compared on one shared pixel set: pixels in both runs' fit pixels. Each run is also scored on its own pixels.
Scores: the four r's of ``compute_metrics`` with their ceilings, and the per-stimulus mean-map r.

Writes ``results/c1_scores.csv``, ``results/c1_per_stimulus.csv`` and ``results/c1_pixel_r.png``.

    scripts/py experiments/hull_revised/compare_c1.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root

HERE = Path(__file__).resolve().parent
D = "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
RUNS = {"hull 0.80 (current)": ("global__shapes-no1.9-trainmean", "mean_map__shapes-no1.9"),
        "activation mask": ("global__shapes-no1.9-actmask", "mean_map__shapes-no1.9-actmask")}
SHAPES = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
          "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
          "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
KEYS = ["pixel_r_trials", "trial_r", "mean_map_r", "pixel_r_stimuli"]


def main() -> None:
    repo = project_root()
    out = HERE / "results"; out.mkdir(parents=True, exist_ok=True)
    data = {}
    for k, (run, mm) in RUNS.items():
        rd = repo / D / run
        px = np.load(rd / "fit_pixels.npy").astype(bool)
        y, stim, m_trial, preds, _, _ = fair_predictions({"c1": rd}, repo / D / mm, SHAPES)
        data[k] = dict(px=px, y=y, stim=stim, yh=preds["c1"][0], m=m_trial)
    shared = np.logical_and.reduce([d["px"] for d in data.values()])
    print("pixels: " + ", ".join(f"{k} {d['px'].sum()}" for k, d in data.items()) + f"; shared {shared.sum()}")

    rows, per, pixmaps = [], [], {}
    for k, d in data.items():
        cols = shared[d["px"]]                                  # columns of this run that are shared pixels
        for where, sel in [("shared pixels", cols), ("own pixels", np.ones_like(cols))]:
            for model, yh in [("C+1", d["yh"]), ("average map", d["m"])]:
                res = compute_metrics(d["y"][:, sel], yh[:, sel], d["stim"])
                s = res["summary"]
                rows.append({"fit mask": k, "scored on": where, "n pixels": int(sel.sum()), "model": model,
                             **{x: s[x] for x in KEYS}, **{f"{x} ceiling": s[f"{x}_ceiling"] for x in KEYS}})
                if where == "shared pixels":
                    p = res["per_stimulus"].set_index("stimulus")
                    per.append(p["mean_map_r"].rename(f"{model}, fit on {k}"))
                    if model == "C+1":
                        m = np.full(shared.shape, np.nan); m[shared] = res["pixels"]["pixel_r_trials"]; pixmaps[k] = m
                        ceiling = p["mean_map_r_ceiling"].rename("ceiling (same data, shared pixels)")
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "c1_scores.csv", index=False)
    pt = pd.concat(per + [ceiling], axis=1)
    pt.to_csv(out / "c1_per_stimulus.csv")
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_columns", 20):
        print(tab[["fit mask", "scored on", "n pixels", "model", *KEYS, "pixel_r_trials ceiling"]].to_string(index=False))
        print("\nmean-map r per stimulus (shared pixels):\n" + pt.round(3).to_string())

    rr, cc = np.nonzero(shared)
    win = (slice(max(rr.min() - 3, 0), rr.max() + 4), slice(max(cc.min() - 3, 0), cc.max() + 4))
    a, b = pixmaps.values()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for axx, img, t, kw in [(ax[0], a, f"C+1 fit on {list(pixmaps)[0]}", dict(cmap="viridis", vmin=-0.1, vmax=0.5)),
                            (ax[1], b, f"C+1 fit on {list(pixmaps)[1]}", dict(cmap="viridis", vmin=-0.1, vmax=0.5)),
                            (ax[2], b - a, "difference (activation − hull)", dict(cmap="RdBu_r", vmin=-0.2, vmax=0.2))]:
        im = axx.imshow(img[win], **kw); axx.set_title(t, fontsize=9); axx.set_xticks([]); axx.set_yticks([])
        fig.colorbar(im, ax=axx, fraction=0.046)
    fig.suptitle(f"Pixel r across held-out trials, fair intercept, on the {shared.sum()} shared pixels", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "c1_pixel_r.png", dpi=130); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
