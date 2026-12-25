#!/usr/bin/env python3
"""Scores of the final runs, V1 evaluation area only (fit mask below the vertical meridian).

Every prediction = the fold's average training map + what the model adds for the image.
  map r       r over pixels between predicted and measured mean map (average map included)
  specific r  the same with the average training map subtracted from both
  pixel r     per pixel, r over all held-out trials, average training map subtracted from both; mean over pixels
Map and specific r: mean over the five shape groups, and over the six letters (a letter's sessions averaged first).
Ceilings: split halves of the test trials (map, specific), one-way ANOVA (pixel). ``other letters``: the measured mean
map of the session's other letters, no image used. ``shuffled``: pixel r with conditions' predictions permuted (~0).

    scripts/py Reports/ISFN_Poster/scripts/score_final.py --prefix final7
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from final_common import MODELS, REPO, SETS, folder, group, load
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.evaluation.readout_metrics import compute_metrics

r = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else np.nan

def rcol(a, b):
    a, b = a - a.mean(0), b - b.mean(0); n = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.where(n > 1e-15, (a * b).sum(0) / np.maximum(n, 1e-15), np.nan)

def halves(Y, rng, n=50):
    if len(Y) < 4: return np.nan
    h = [r(Y[p[:len(p) // 2]].mean(0), Y[p[len(p) // 2:]].mean(0)) for p in (rng.permutation(len(Y)) for _ in range(n))]
    m = np.mean(h); return np.sqrt(max(2 * m / (1 + m), 0))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default=load_agreed()["run_prefix"])
    ap.add_argument("--allow-old-rules", action="store_true", help="look at older runs anyway; output files are marked NOT-AGREED")
    a = ap.parse_args(); mark = require_agreed(a.prefix, allow_old=a.allow_old_rules)
    rng = np.random.default_rng(0); per, tot = [], []
    for sname, tags in SETS.items():
        ref_done = False
        for model, key in MODELS.items():
            if not all((folder(key, t, a.prefix) / "summary.json").exists() for t in tags): continue
            F = [f for t in tags for f in load(key, t, a.prefix)]
            for f in F:
                for c in np.unique(f["cond"]):
                    k = f["cond"] == c; Y = f["y"][k]; m, add, avg = Y.mean(0), f["add"][k].mean(0), f["avg"]
                    row = dict(set=sname, condition=c, group=group(c), kind="letters" if c.startswith("letter") else "shapes", n=int(k.sum()))
                    per.append(dict(row, model=model, map_r=r(m, avg + add), specific_r=r(m - avg, add)))
                    if not ref_done: per.append(dict(row, model="ceiling", map_r=halves(Y, rng), specific_r=halves(Y - avg, rng)))
            y = np.concatenate([f["y"] - f["avg"] for f in F]); p = np.concatenate([f["add"] for f in F]); c = np.concatenate([f["cond"] for f in F])
            let = np.char.startswith(c, "letter")
            if sname == "new shape" and not ref_done:
                M = {q: np.concatenate([f["y"][f["cond"] == q] for f in F if (f["cond"] == q).any()]).mean(0) for q in np.unique(c[let])}
                av = {q: next(f["avg"] for f in F if (f["cond"] == q).any()) for q in M}
                O = {}
                for q in M:
                    o = np.mean([M[w] for w in M if w != q and w.split("@")[1] == q.split("@")[1]], 0)
                    O[q] = o - av[q]
                    per.append(dict(set=sname, condition=q, group=group(q), kind="letters", n=0, model="other letters", map_r=r(M[q], o), specific_r=r(M[q] - av[q], o - av[q])))
                tot.append(dict(set=sname, kind="letters", model="other letters", shuffled=np.nan,
                                pixel_r=np.nanmean(rcol(y[let], np.stack([O[q] for q in c[let]])))))
            for kind, k in dict(shapes=~let, letters=let, all=np.ones(len(c), bool)).items():
                if k.sum() == 0 or (kind == "all" and (let.all() or not let.any())): continue
                u = np.unique(c[k]); sh = []
                for _ in range(5 if model != "average map" else 0):
                    q = dict(zip(u, rng.permutation(u))); mean = {w: p[k][c[k] == w].mean(0) for w in u}
                    sh.append(np.nanmean(rcol(y[k], np.stack([mean[q[w]] for w in c[k]]))))
                tot.append(dict(set=sname, kind=kind, model=model, pixel_r=np.nanmean(rcol(y[k], p[k])) if model != "average map" else np.nan, shuffled=np.mean(sh) if sh else np.nan))
                if not ref_done:
                    tot.append(dict(set=sname, kind=kind, model="ceiling", pixel_r=compute_metrics(y[k], y[k], c[k])["summary"]["pixel_r_trials_ceiling"], shuffled=np.nan))
            ref_done = True
    per, tot = pd.DataFrame(per), pd.DataFrame(tot); out = REPO / "Reports/ISFN_Poster/results"; out.mkdir(exist_ok=True)
    b = per.groupby(["set", "kind", "model", "group"], sort=False)[["map_r", "specific_r"]].mean().groupby(["set", "kind", "model"], sort=False).mean().reset_index()
    s = b.merge(tot, how="outer", on=["set", "kind", "model"]); order = [*MODELS, "other letters", "ceiling"]
    s = s.sort_values(["set", "kind", "model"], key=lambda v: v.map({n: i for i, n in enumerate([*SETS, "shapes", "letters", "all", *order])})).round(3)
    per.round(3).to_csv(out / f"{a.prefix}{mark}__per_condition.csv", index=False); s.to_csv(out / f"{a.prefix}{mark}__scores.csv", index=False)
    print(s.to_string(index=False))
if __name__ == "__main__": main()
