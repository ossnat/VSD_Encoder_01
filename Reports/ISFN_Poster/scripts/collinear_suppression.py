#!/usr/bin/env python3
"""Collinear suppression along vertical lines: measured maps against the held-out predictions of the agreed runs.

Suppression index as in Joanna Molad's thesis (eq. 11): SI = (ends - centre) / (ends + centre), on dF/F of the mean map.
ends: V1 pixels whose image position (Schira map) lies on the line within --radius deg of an end, averaged per end and
then over the two ends; centre: within --radius deg of the middle. SI > 0: weaker in the middle. The predictions are
the scored ones (average map + what the model adds). 95% intervals of the measured SI: resampled trials.

    scripts/py Reports/ISFN_Poster/scripts/collinear_suppression.py [--radius 0.12]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from final_common import MODELS, REPO, SETS, load, v1_area
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.paths import resolve_data_path
from src.schira_encoding.lut import SchiraLUT
ap = argparse.ArgumentParser(); ap.add_argument("--radius", type=float, default=.12); a = ap.parse_args()
pre = load_agreed()["run_prefix"]; require_agreed(pre); PPD = 35.
man = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)).set_index("trial_global_id")
lut = SchiraLUT.load(REPO / "experiments/schira_and_reg_revised/lut/lut__set-revised_201118__anchor-201118a__vsd-100x100__canvas-210__input-224.npz")
area = v1_area(pre); at = np.stack([lut.stim_row[area], lut.stim_col[area]], 1); half = np.hypot(*[np.gradient(lut.stim_row)[1], np.gradient(lut.stim_col)[1]])[area]


def line(path):
    g = np.asarray(Image.open(resolve_data_path(path, REPO)).convert("L"), float); s = g.shape[0] / lut.canvas_size; ink = np.abs(g - np.median(g)) > 20
    col = np.flatnonzero(ink.sum(0) > .8 * PPD * s)                       # columns with a vertical line of ~1 deg
    if not len(col): return None
    col = col[col < col[0] + 4]; r = np.flatnonzero(ink[:, col].any(1))
    return np.array([r[0], (r[0] + r[-1]) / 2, r[-1]]) / s, col.mean() / s


def si(v, roi): e = (v[..., roi[0]].mean(-1) + v[..., roi[2]].mean(-1)) / 2; c = v[..., roi[1]].mean(-1); return (e - c) / (e + c)


rows = []
for test in ("new shape", "new location"):
    data = {m: {} for m in ("average map", "full linear map", "C+1", "combined")}
    for m in data:
        for t in SETS[test]:
            for f in load(MODELS[m], t, pre):
                for c in np.unique(f["cond"]):
                    k = f["cond"] == c; data[m][c] = f["y"][k], f["avg"] + f["add"][k].mean(0), f["avg"], man.image_path[f["trial"][k][0]]
    for c, (y, _, _, path) in data["C+1"].items():
        if not (c.startswith("letter") or c == "bar_vertical_1"): continue
        L = line(path)
        if L is None: continue
        near = [np.flatnonzero(np.hypot(at[:, 0] - r, at[:, 1] - L[1]) < a.radius * PPD) for r in L[0]]
        base = 1. if np.median(y) > .5 else 0.; n = [len(q) for q in near]
        if min(n) < 5: print("skipped, too few V1 pixels:", c, n); continue
        rng = np.random.default_rng(0); b = [si(y[rng.integers(0, len(y), len(y))].mean(0) - base, near) for _ in range(1000)]
        rows.append(dict(test=test, cond=c, trials=len(y), px="/".join(map(str, n)), top=1e4 * (y.mean(0) - base)[near[0]].mean(), mid=1e4 * (y.mean(0) - base)[near[1]].mean(), bottom=1e4 * (y.mean(0) - base)[near[2]].mean(),
                         measured=si(y.mean(0) - base, near), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), **{m: si(data[m][c][1] - base, near) for m in data}))
d = pd.DataFrame(rows).round(3); d.to_csv(REPO / f"Reports/ISFN_Poster/results/{pre}__collinear_suppression__r{a.radius}.csv", index=False); print(d.to_string(index=False))
print(d.groupby("test")[["measured", "average map", "full linear map", "C+1", "combined"]].mean().round(3).to_string())
