#!/usr/bin/env python3
"""Does training on the letters help or hurt the shapes? Shared-weights (global) readout, with vs without letters.

Both runs predict the same held-out shapes (same test trials, same fit pixels). Each run gets its OWN fair intercept:
its prediction is shifted per pixel so that its mean over the fold's training trials equals the measured training
mean of that run (``yhat - yhat_train_mean + y_train_mean``), so the run without letters never sees letter data, not
even through the intercept. The average-map baseline of each training set (its ``y_train_mean``) is scored too.

Scores: the four r's of ``compute_metrics`` (trial-weighted) and the category-balanced trial / mean-map r (script 43:
vertical bar, horizontal bar, triangle, points and circles weighted equally). Writes ``letters_ablation.csv``.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.model_comparison import load_run_folds
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config

RUNS = {"with letters": "global", "without letters": "global_noletters"}   # readouts of --run-set


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_set_arg(ap)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.out = args.out or out_dir(repo, args.run_set, "letters_ablation")
    args.out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("s43", repo / "scripts/43_category_balanced_scores.py")
    s43 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s43)
    stimuli = s43.STIM

    px = {k: np.load(run_dir(repo, args.run_set, v) / "fit_pixels.npy") for k, v in RUNS.items()}
    if not np.array_equal(*px.values()):
        raise SystemExit("fit pixels differ between the runs")
    rows, y_ref = [], None
    for label, run in RUNS.items():
        folds = load_run_folds(run_dir(repo, args.run_set, run), stimuli)
        y = np.concatenate([folds[s]["y"] for s in stimuli])
        stim = np.concatenate([np.full(len(folds[s]["y"]), s) for s in stimuli])
        if y_ref is None:
            y_ref = y
        elif not np.allclose(y, y_ref, atol=1e-7):
            raise SystemExit("test trials differ between the runs")
        fair = np.concatenate([folds[s]["yhat"] - folds[s]["yhat_train_mean"][None] + folds[s]["y_train_mean"][None]
                               for s in stimuli])
        mean_map = np.concatenate([np.repeat(folds[s]["y_train_mean"][None], len(folds[s]["y"]), 0) for s in stimuli])
        for model, yh in ((f"shared weights, {label}", fair), (f"average map, {label}", mean_map)):
            res = compute_metrics(y, yh, stim)
            per = res["per_stimulus"].set_index("stimulus")
            per["group"] = [s43.GROUP.get(s, s43.DEFAULT_GROUP) for s in per.index]
            bal = per.groupby("group")[["trial_r", "mean_map_r"]].mean().mean()
            rows.append({"model": model, **{k: res["summary"][k] for k in
                         ("trial_r", "mean_map_r", "pixel_r_trials", "pixel_r_stimuli")},
                         "trial_r_balanced": bal["trial_r"], "mean_map_r_balanced": bal["mean_map_r"]})
    out = pd.DataFrame(rows).set_index("model")
    out.to_csv(args.out / "letters_ablation.csv")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
