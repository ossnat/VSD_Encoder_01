#!/usr/bin/env python3
"""Does fitting on the activation mask (instead of the current hull) make a readout better? All readouts.

For every readout with a run on both masks: fair-intercept predictions of each fit, scored on the same pixels (those
in both runs' fit pixels): the four r's, and the 5-group balanced trial r / mean-map r (script 43 groups). Readouts
without an activation-mask run yet are skipped. Writes ``results/fit_mask_effect.csv``.

    scripts/py experiments/hull_revised/fit_mask_effect.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root

HERE = Path(__file__).resolve().parent
D = "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
READOUTS = {"C+1": ("global__shapes-no1.9-trainmean", "global__shapes-no1.9-actmask"),
            "gain": ("gain__shapes-no1.9", "gain__shapes-no1.9-actmask"),
            "full linear map": ("flattened__shapes-no1.9", "flattened__shapes-no1.9-actmask"),
            "pixel-wise": ("local__shapes-no1.9", "local__shapes-no1.9-actmask")}
MEAN_MAP = ("mean_map__shapes-no1.9", "mean_map__shapes-no1.9-actmask")
MASKS = ("hull 0.80", "activation mask")
SHAPES = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
          "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
          "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
KEYS = ["pixel_r_trials", "trial_r", "mean_map_r", "pixel_r_stimuli"]


def main() -> None:
    repo = project_root()
    spec = importlib.util.spec_from_file_location("s43", repo / "scripts/43_category_balanced_scores.py")
    s43 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s43)
    have = {r: v for r, v in READOUTS.items() if all((repo / D / x / "summary.json").is_file() for x in v)}
    print(f"readouts on both masks: {', '.join(have)}")
    data = {}
    for i, mask in enumerate(MASKS):
        mm = repo / D / MEAN_MAP[i]
        y, stim, m_trial, preds, _, _ = fair_predictions({r: repo / D / v[i] for r, v in have.items()}, mm, SHAPES)
        data[mask] = dict(px=np.load(mm / "fit_pixels.npy").astype(bool), y=y, stim=stim, m=m_trial, preds=preds)
    shared = np.logical_and.reduce([d["px"] for d in data.values()])
    rows = []
    for mask, d in data.items():
        cols = shared[d["px"]]
        for model, yh in [*((r, d["preds"][r][0]) for r in have), ("average map", d["m"])]:
            res = compute_metrics(d["y"][:, cols], yh[:, cols], d["stim"])
            per = res["per_stimulus"].set_index("stimulus")
            per["group"] = [s43.GROUP.get(x, s43.DEFAULT_GROUP) for x in per.index]
            g = per.groupby("group")[["trial_r", "mean_map_r", "mean_map_r_ceiling"]].mean().mean()
            s = res["summary"]
            rows.append({"readout": model, "fit on": mask, "n shared px": int(shared.sum()), **{k: s[k] for k in KEYS},
                         "trial_r_balanced": g["trial_r"], "mean_map_r_balanced": g["mean_map_r"],
                         **{f"{k}_ceiling": s[f"{k}_ceiling"] for k in KEYS},
                         "mean_map_r_ceiling_balanced": g["mean_map_r_ceiling"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / "results/fit_mask_effect.csv", index=False)
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(tab[["readout", "fit on", *KEYS, "trial_r_balanced", "mean_map_r_balanced"]].to_string(index=False))
        print(tab.iloc[0][[c for c in tab if "ceiling" in c]].to_string())


if __name__ == "__main__":
    main()
