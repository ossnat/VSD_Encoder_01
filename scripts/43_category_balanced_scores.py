#!/usr/bin/env python3
"""Category-balanced scores of the fair model comparison (script 39 inputs, no refit).

Why: 9 of the 12 held-out shapes are round (6 circle contours and filled discs, 3 points) and only one each is a
vertical bar, a horizontal bar and a triangle. Averaging over trials or stimuli then favours whatever predicts round blobs,
including the average-map baseline (the training mean map is itself mostly round shapes).

Here each shape group gets equal weight: per-stimulus scores (trial spatial r = mean over that stimulus's trials,
mean-map spatial r, and their noise ceilings, from ``compute_metrics``) are averaged within a group, then the groups
are averaged. Groups (5, meeting 20/12): vertical bar, horizontal bar, triangle, points (black 0.05 and 0.1, white
0.1) and circles (the 6 larger contours and filled discs). Before 20/12 points and circles were one "round" group.
The trial-weighted (unbalanced) values are written next to them for comparison.

Writes ``balanced_scores.csv`` and ``per_stimulus_scores.csv`` into ``--out``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config

RUNS = {"global": "global", "gain": "gain", "local": "local", "flattened": "flattened"}   # readouts of --run-set;  # factorized: off until refit (worklog 2026-11-29, item 9)
GROUP = {"black_bar_vertical_1": "vertical bar", "black_bar_horizontal_1": "horizontal bar",
         "black_triangle_contour_0.8": "triangle",
         "black_point_0.05": "points", "black_point_0.1": "points", "white_point_0.1": "points"}
DEFAULT_GROUP = "circles"                    # the other round shapes: circle contours and filled discs
STIM = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
        "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
        "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
KEYS = ["trial_r", "trial_r_ceiling", "mean_map_r", "mean_map_r_ceiling"]


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_set_arg(ap)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.out = args.out or out_dir(repo, args.run_set, "balanced")
    args.out.mkdir(parents=True, exist_ok=True)

    runs = {k: run_dir(repo, args.run_set, v) for k, v in RUNS.items()}
    y, stim, m_trial, preds, _, _ = fair_predictions(runs, run_dir(repo, args.run_set, "mean_map"), STIM)
    models = {k: preds[k][0] for k in runs} | {"mean_map": m_trial}

    rows, per_all = [], []
    for name, yh in models.items():
        res = compute_metrics(y, yh, stim)
        per = res["per_stimulus"].set_index("stimulus")[KEYS].copy()
        per["group"] = [GROUP.get(s, DEFAULT_GROUP) for s in per.index]
        per["model"] = name
        per_all.append(per.reset_index())
        bal = per.groupby("group")[KEYS].mean().mean()
        rows.append({"model": name, **{f"{k}_balanced": bal[k] for k in KEYS},
                     **{f"{k}_trial_weighted": res["summary"][k] for k in KEYS}})
    out = pd.DataFrame(rows)
    out.to_csv(args.out / "balanced_scores.csv", index=False)
    per_all = pd.concat(per_all)
    per_all.to_csv(args.out / "per_stimulus_scores.csv", index=False)
    grp = per_all.groupby(["model", "group"])[KEYS].mean().round(3)
    grp.to_csv(args.out / "group_scores.csv")
    with pd.option_context("display.width", 200):
        print(grp.unstack("model")[["mean_map_r", "mean_map_r_ceiling"]].to_string(), "\n")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(out[["model", "trial_r_trial_weighted", "trial_r_balanced", "trial_r_ceiling_balanced",
                   "mean_map_r_trial_weighted", "mean_map_r_balanced", "mean_map_r_ceiling_balanced"]])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
