"""Experiment: shapes vs letters, one fold each way (no leave-one-out).

* shapes → letters: train on the 12 shapes, test on the 6 letters (sessions 201118c, d; 201118a is train-only).
* letters → shapes: train on the letters (201118a, c, d), test on the 12 shapes.

The 1.9 ring is left out of both. Runs: script 35 ``--test-group`` with ``--run-tag shapes-to-letters`` /
``letters-to-shapes`` on the hull 0.80 fit mask (the activation mask, built from the shapes, misses much of the
letters' response). Fair intercept as everywhere: ``yhat - yhat_train_mean + y_train_mean``, so the average map is the
training group's mean map. Noise ceilings come from the test trials (odd vs even), so they belong to the test group.
Each letter is scored as two conditions (letter @ session: two positions), so the ceilings don't count the position
difference as noise; the balanced letter score averages a letter's sessions first. For reference, the leave-one-shape-out runs on the same pixels (hull 0.80) are scored the same way.

Writes ``results/group_scores.csv`` and ``results/per_stimulus.csv``.

    scripts/py experiments/shapes_vs_letters/score_groups.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.readout_metrics import compute_metrics
from src.paths import project_root

repo = project_root()
_spec = importlib.util.spec_from_file_location("s43", repo / "scripts/43_category_balanced_scores.py")
s43 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s43)

D = repo / "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
READOUTS = {"C+1": "global", "gain": "gain", "full linear map": "flattened", "pixel-wise": "local",
            "average map": "mean_map"}
SPLITS = {"shapes → letters": ("shapes-to-letters", "group__letters.npz"),
          "letters → shapes": ("letters-to-shapes", "group__shapes.npz")}
# leave-one-shape-out reference on the hull (same fit pixels): run of each readout
LOO = {"C+1": "global__shapes-no1.9-trainmean", "gain": "gain__shapes-no1.9", "full linear map": "flattened__shapes-no1.9",
       "pixel-wise": "local__shapes-no1.9", "average map": "mean_map__shapes-no1.9"}
KEYS = ["pixel_r_trials", "trial_r", "mean_map_r", "pixel_r_stimuli"]
BAL = ["trial_r", "mean_map_r", "trial_r_ceiling", "mean_map_r_ceiling"]
OUT = Path(__file__).resolve().parent / "results"


def fair(f: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(f, allow_pickle=True)
    y, yh = d["y"].astype(np.float64), d["yhat"].astype(np.float64)
    stim, date = d["stimulus_id"].astype(str), d["date"].astype(str)
    # a letter is shown at a different position in each session: each (letter, session) is its own test condition,
    # otherwise the ceilings count the position difference as noise while the models predict it
    cond = np.array([f"{s}@{t}" if s.startswith("letter") else s for s, t in zip(stim, date)])
    return y, yh - d["yhat_train_mean"][None] + d["y_train_mean"][None], cond, date


def balanced(per: pd.DataFrame) -> dict:
    """Shapes: mean over the 5 groups of script 43; letters: mean over the 6 letters (each letter: mean of its sessions)."""
    g = [s43.GROUP.get(s, s43.DEFAULT_GROUP) if not s.startswith("letter") else s.split("@")[0] for s in per.index]
    grp = per[BAL].groupby(g).mean()
    return {f"{b}_balanced": grp[b].mean() for b in BAL}


def score(label: str, y, yh, stim, rows, per_rows, extra=None):
    res = compute_metrics(y, yh, stim)
    s = res["summary"]
    per = res["per_stimulus"].set_index("stimulus")
    rows.append({**(extra or {}), "model": label, **{k: s[k] for k in KEYS}, **{f"{k}_ceiling": s[f"{k}_ceiling"] for k in KEYS},
                 **balanced(per)})
    for st, r in per.iterrows():
        per_rows.append({**(extra or {}), "model": label, "stimulus": st, **{b: r[b] for b in BAL}})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, per_rows = [], []
    for split, (tag, fold) in SPLITS.items():
        for label, ro in READOUTS.items():
            f = D / f"{ro}__{tag}" / "predictions" / fold
            if not f.is_file():
                print(f"missing: {f.parent.parent.name}"); continue
            y, yh, stim, date = fair(f)
            score(label, y, yh, stim, rows, per_rows, {"split": split})
            if split.endswith("letters") and label == "average map":
                print("letter test trials per session:", dict(pd.Series(date).value_counts()))
    # reference: leave one shape out, same pixels
    for label, run in LOO.items():
        parts = [fair(f) for f in sorted((D / run / "predictions").glob("stimulus__*.npz"))
                 if not f.stem.endswith("_1.9")]                      # the 12 shapes
        y, yh, stim = (np.concatenate([p[i] for p in parts]) for i in range(3))
        assert len(set(stim)) == 12, sorted(set(stim))
        score(label, y, yh, stim, rows, per_rows, {"split": "leave one shape out"})
    tab, per = pd.DataFrame(rows), pd.DataFrame(per_rows)
    tab.to_csv(OUT / "group_scores.csv", index=False); per.to_csv(OUT / "per_stimulus.csv", index=False)
    cols = ["pixel_r_trials", "trial_r", "mean_map_r", "pixel_r_stimuli", "trial_r_balanced", "mean_map_r_balanced"]
    with pd.option_context("display.width", 250):
        for split, t in tab.groupby("split", sort=False):
            t = t.set_index("model")
            ceil = t.iloc[0][[f"{c}_ceiling" for c in KEYS] + ["trial_r_ceiling_balanced", "mean_map_r_ceiling_balanced"]]
            print(f"\n== {split} ==\n" + t[cols].round(3).to_string())
            print("ceiling: " + ", ".join(f"{k.replace('_ceiling', '')} {v:.3f}" for k, v in ceil.items()))
        p = per[per.split != "leave one shape out"].pivot_table(index=["split", "stimulus"], columns="model",
                                                                values="mean_map_r", sort=False)
        print("\nper stimulus, mean-map r:\n" + p.round(2).to_string())


if __name__ == "__main__":
    main()
