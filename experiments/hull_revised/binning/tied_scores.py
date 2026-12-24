"""Experiment: pixel-wise readout with channel weights tied within k×k pixel blocks (script 35 ``--tie-bins k``),
compared with the plain pixel-wise readout, gain, C+1 and the average map, all fitted and scored on the activation
mask, with the fair intercept, after k×k binning at scoring time (1, 2, 4). Same scoring as ``bin_scores.py``.

Tied: each pixel keeps its own Schira-warped features and its own prediction; only the weights are shared by the
pixels of a block (fitted on all of them together). Writes ``results/tied_scores.csv``.

    scripts/py experiments/hull_revised/binning/tied_scores.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bin_scores as bs
from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root

RUNS = {"pixel-wise": "local__shapes-no1.9-actmask",
        "pixel-wise, tied 2×2": "local__shapes-no1.9-actmask-tie2",
        "pixel-wise, tied 4×4": "local__shapes-no1.9-actmask-tie4",
        "C+1": "global__shapes-no1.9-actmask",
        "gain": "gain__shapes-no1.9-actmask"}
MEAN_MAP = "mean_map__shapes-no1.9-actmask"
BINS = (1, 2, 4)


def main() -> None:
    repo = project_root()
    mm = repo / bs.D / MEAN_MAP
    have = {r: repo / bs.D / v for r, v in RUNS.items() if (repo / bs.D / v / "summary.json").is_file()}
    print("runs:", ", ".join(have), "| missing:", ", ".join(set(RUNS) - set(have)) or "none")
    px = np.load(mm / "fit_pixels.npy").astype(bool)
    y, stim, m_trial, preds, _, _ = fair_predictions(have, mm, bs.SHAPES)
    rows = []
    for k in BINS:
        a, _ = bs.bin_matrix(px, k)
        for model, yh in [*((r, preds[r][0]) for r in have), ("average map", m_trial)]:
            res = compute_metrics(y @ a, yh @ a, stim)
            s = res["summary"]
            per = res["per_stimulus"].set_index("stimulus")[bs.BAL].copy()
            per["group"] = [bs.s43.GROUP.get(x, bs.s43.DEFAULT_GROUP) for x in per.index]
            grp = per.groupby("group")[bs.BAL].mean().reindex(bs.GROUPS)
            rows.append({"bin": f"{k}×{k}", "model": model, **{key: s[key] for key in bs.KEYS},
                         **{f"{key}_ceiling": s[f"{key}_ceiling"] for key in bs.KEYS},
                         **{f"{b}_balanced": grp[b].mean() for b in bs.BAL},
                         **{f"mean_map_r [{g}]": grp.loc[g, "mean_map_r"] for g in bs.GROUPS}})
    tab = pd.DataFrame(rows)
    out = bs.HERE / "results"; out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "tied_scores.csv", index=False)
    cols = [*bs.KEYS, "trial_r_balanced", "mean_map_r_balanced"]
    with pd.option_context("display.width", 250):
        for key in cols:
            print(f"\n{key}:\n" + tab.pivot_table(index="model", columns="bin", values=key, sort=False).round(3).to_string())
        print("\nceilings:\n" + tab.drop_duplicates("bin").set_index("bin")[
            [f"{c}_ceiling" for c in bs.KEYS] + ["mean_map_r_ceiling_balanced", "trial_r_ceiling_balanced"]].round(3).to_string())
        print("\nper group, mean-map r, 1×1:\n" + tab[tab.bin == "1×1"].set_index("model")[
            [f"mean_map_r [{g}]" for g in bs.GROUPS]].round(2).to_string())


if __name__ == "__main__":
    main()
