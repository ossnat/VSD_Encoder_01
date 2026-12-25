#!/usr/bin/env python3
"""Paired model comparisons on map r, with Holm correction for the number of comparisons.

Unit: held-out stimulus (a letter's sessions averaged). Exact two-sided sign-flip test. Families corrected separately:
  poster   the four poster models, all pairs (6), per test
  all      every comparison we looked at, all pairs of the eight models (28), per test
New shape: 15 stimuli. New location: 6 letters (three fitted models only, one per session: read with care).

    scripts/py Reports/ISFN_Poster/scripts/compare_models.py
"""
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from src.evaluation.agreed_settings import load_agreed, require_agreed

POSTER = ["average map", "full linear map", "C+1", "combined"]


def sign_flip(x):
    n = len(x); s = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    return float((np.abs(s @ x) / n >= abs(x.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


def main():
    a = load_agreed(); pre = a["run_prefix"]; require_agreed(pre); out = Path(__file__).resolve().parents[1] / "results"; res = []
    d = pd.read_csv(out / f"{pre}__per_condition.csv"); d["stim"] = d.condition.str.split("@").str[0]
    for test in ("new shape", "new location"):
        t = d[d.set == test].pivot_table(index="stim", columns="model", values="map_r")
        for family, models in (("poster", POSTER), ("all", list(a["models"]))):
            r = pd.DataFrame([dict(test=test, family=family, model=y, against=x, diff=(t[y] - t[x]).mean(), better=f"{(t[y] > t[x]).sum()}/{len(t)}", p=sign_flip((t[y] - t[x]).to_numpy()))
                              for x, y in combinations(models, 2)])
            res.append(r.assign(p_holm=holm(r.p)))
        print(test, t[POSTER + ["ceiling"]].mean().round(3).to_dict())
    r = pd.concat(res); r.round(4).to_csv(out / f"{pre}__paired_tests.csv", index=False)
    print(r[r.family == "poster"].round(4).to_string(index=False)); k = r.family == "all"
    print(r[k & (r.model.isin(["combined", "all-in", "C+1 + learned Schira", "gain"]) | r.against.isin(["C+1"]))].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
