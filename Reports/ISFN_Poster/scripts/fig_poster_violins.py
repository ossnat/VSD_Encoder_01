#!/usr/bin/env python3
"""Poster violins: map similarity and per-pixel score of each model, novel stimuli and novel locations.

  map similarity   one r per stimulus, across V1 pixels: predicted against measured mean map (a letter's sessions averaged)
  per-pixel score  one r per V1 pixel, across held-out trials, average training map subtracted from both

    scripts/py Reports/ISFN_Poster/scripts/fig_poster_violins.py
    scripts/py Reports/ISFN_Poster/scripts/fig_poster_violins.py --zurawel path/to/zurawel_predictions

Needs the agreed runs in their usual folder (final_common.RUNS) and the score tables of score_final.py in
Reports/ISFN_Poster/results. Without --zurawel only the four other models are drawn.

The Zurawel folder has one subfolder per test: new-shape, new-location-201118a, new-location-201118c, new-location-201118d.
Each subfolder holds
  fit_pixels.npy       100 x 100 bool, the predicted pixels (has to include all scored V1 pixels)
  predictions/*.npz    one file per fold (held-out stimulus, or the held-out location), with
      trial_global_id  (trials,)          the held-out trials, any order
      yhat             (trials, pixels)   predicted maps; pixels in the order of fit_pixels, map[fit_pixels]
      yhat_train_mean  (pixels,)          mean prediction over the fold's training trials
      y, y_train_mean  optional           measured maps and average training map; if present, they are compared with ours
Measured maps and the average training map always come from the agreed runs. The script stops if trials or pixels are missing.
It can't see how the model was trained: training trials and the penalty rule have to follow configs/comparison/agreed.yaml.

Writes to Reports/ISFN_Poster/graphs: {prefix}__violins.svg / .png, __violins_means.csv, and __violins_values.npz (every r).
"""
import argparse, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
sys.path.insert(0, str(Path(__file__).parent))
from final_common import MODELS, REPO, SETS, load, v1_area
from src.evaluation.agreed_settings import load_agreed, require_agreed

ROWS = [("Zurawel", "Zurawel", "#d6336c"), ("full linear map", "Linear", "#f47230"), ("C+1", "Retinotopic", "#00b894"),
        ("pixel-wise", "Retinotopic,\nlocal weights", "#8a63c7"), ("combined", "Retinotopic\n+ linear", "#257de0")]
TESTS = [("new shape", "all", "Novel stimuli"), ("new location", "letters", "Novel locations")]
MEASURES = [("map", "Map similarity (r)", .3, [.4, .6, .8, 1]), ("pixel", "Per-pixel score (r)", -.8, [-.5, 0, .5, 1])]
GREY = "#666666"


def load_zurawel(root: Path, tag: str, prefix: str) -> list[dict]:
    """Zurawel predictions in the form of final_common.load; the measured maps are those of the agreed runs."""
    area, px = v1_area(prefix), np.load(root / tag / "fit_pixels.npy")
    if px.shape != area.shape or px.dtype != bool or not px[area].all():
        raise SystemExit(f"STOPPED, {tag}: fit_pixels.npy has to be a {area.shape} bool array that includes all {area.sum()} scored pixels")
    at = area[px]
    files = [(f.name, dict(np.load(f))) for f in sorted((root / tag / "predictions").glob("*.npz"))]
    out = []
    for ref in load("global", tag, prefix):
        want = np.sort(ref["trial"])
        z = next((z for _, z in files if np.array_equal(np.sort(z["trial_global_id"]), want)), None)
        if z is None:
            raise SystemExit(f"STOPPED, {tag}: no file has exactly the {len(want)} held-out trials of fold {ref['fold']}")
        if z["yhat"].shape != (len(want), px.sum()) or z["yhat_train_mean"].shape != (px.sum(),):
            raise SystemExit(f"STOPPED, {tag}, {ref['fold']}: yhat {z['yhat'].shape}, yhat_train_mean {z['yhat_train_mean'].shape}; "
                             f"expected ({len(want)}, {px.sum()}) and ({px.sum()},)")
        order = np.argsort(z["trial_global_id"])[np.argsort(np.argsort(ref["trial"]))]
        add = (z["yhat"][order].astype(float) - z["yhat_train_mean"])[:, at]
        if not np.isfinite(add).all():
            raise SystemExit(f"STOPPED, {tag}, {ref['fold']}: predictions contain NaN or inf")
        for key, mine, ours in (("y", lambda: z["y"][order][:, at], ref["y"]), ("y_train_mean", lambda: z["y_train_mean"][at], ref["avg"])):
            if key in z and not np.allclose(mine(), ours, rtol=0, atol=1e-6):
                raise SystemExit(f"STOPPED, {tag}, {ref['fold']}: {key} differs from the agreed runs (other data, alignment or training trials)")
        out.append(ref | dict(add=add))
    return out


def map_scores(folds: list[dict]) -> np.ndarray:
    """One r per stimulus; the sessions of a letter are averaged."""
    r = {}
    for f in folds:
        for c in np.unique(f["cond"]):
            k = f["cond"] == c
            r.setdefault(c.split("@")[0], []).append(np.corrcoef(f["y"][k].mean(0), f["avg"] + f["add"][k].mean(0))[0, 1])
    return np.array([np.mean(r[s]) for s in sorted(r)])


def pixel_scores(folds: list[dict]) -> np.ndarray:
    """One r per V1 pixel over all held-out trials."""
    y, p = np.concatenate([f["y"] - f["avg"] for f in folds]), np.concatenate([f["add"] for f in folds])
    y, p = y - y.mean(0), p - p.mean(0); n = np.sqrt((y * y).sum(0) * (p * p).sum(0))
    return np.where(n > 1e-15, (y * p).sum(0) / np.maximum(n, 1e-15), np.nan)


def ceilings(prefix: str, sname: str, kind: str) -> dict:
    res = REPO / "Reports/ISFN_Poster/results"
    per, tot = pd.read_csv(res / f"{prefix}__per_condition.csv"), pd.read_csv(res / f"{prefix}__scores.csv")
    c = per[(per.set == sname) & (per.model == "ceiling")]
    return dict(map=c.groupby(c.condition.str.split("@").str[0]).map_r.mean().mean(),
                pixel=tot[(tot.set == sname) & (tot.kind == kind) & (tot.model == "ceiling")].pixel_r.iloc[0])


def violin(ax, x, i, color, measure):
    """Outline (the data's range +- 2 bandwidths, at most r = 1), a line over the range for the few stimuli, a dot at the mean."""
    d = gaussian_kde(x, bw_method=(lambda q: q.scotts_factor() * .65) if measure == "map" else None); b = np.sqrt(d.covariance[0, 0])
    g = np.linspace(x.min() - 2 * b, min(x.max() + 2 * b, 1), 400); h = d(g); h = h / h.max() * .38
    ax.fill_between(g, i - h, i + h, facecolor=color, alpha=.32, lw=0, zorder=2)
    ax.plot(np.r_[g, g[::-1], g[0]], np.r_[i - h, (i + h)[::-1], i - h[0]], color=color, lw=1.4, zorder=3)
    if measure == "map":
        ax.plot([x.min(), x.max()], [i, i], color=color, lw=2.2, solid_capstyle="round", zorder=3)
    ax.plot(x.mean(), i, "o", ms=10, mfc=color, mec="white", mew=1.6, zorder=5)
    ax.text(1.11, i, f"{x.mean():.2f}", transform=ax.get_yaxis_transform(), fontweight="bold", va="center", ha="right")
    return g[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zurawel", type=Path, help="folder with the Zurawel model's predictions (layout above)")
    ap.add_argument("--prefix", default=load_agreed()["run_prefix"])
    ap.add_argument("--out", type=Path, default=REPO / "Reports/ISFN_Poster/graphs")
    a = ap.parse_args(); require_agreed(a.prefix); a.out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in ROWS if a.zurawel or r[0] != "Zurawel"]; values, table = {}, []
    if a.zurawel:
        print("Zurawel: check by hand that its training trials and penalty rule follow agreed.yaml; this script can't see them.")
    for sname, _, _ in TESTS:
        for m, _, _ in rows:
            F = [f for t in SETS[sname] for f in (load_zurawel(a.zurawel, t, a.prefix) if m == "Zurawel" else load(MODELS[m], t, a.prefix))]
            values[sname, "map", m], values[sname, "pixel", m] = map_scores(F), pixel_scores(F)

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 15, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 11 * (len(rows) + 1) / 6), sharey=True)
    for j, (sname, kind, title) in enumerate(TESTS):
        ceil = ceilings(a.prefix, sname, kind)
        for k, (measure, label, lo, ticks) in enumerate(MEASURES):
            ax = axes[k, j]
            for i, (m, name, color) in enumerate(rows):
                x = values[sname, measure, m]; x = x[np.isfinite(x)]; lo = min(lo, violin(ax, x, i, color, measure))
                table.append(dict(test=title, measure=label, model=name.replace("\n", " "), n=len(x), mean=x.mean(), min=x.min(), max=x.max(), ceiling=ceil[measure]))
            for i in range(len(rows)):
                ax.plot([lo, 1], [i, i], color="#ededed", lw=1, zorder=0)
            c = ceil[measure]; ax.plot([c, c], [-.55, len(rows) - .5], color=GREY, ls=(0, (4, 3)), lw=1.5, zorder=4)
            ax.text(c, -.62, f"Noise ceiling {c:.2f}", ha="right" if measure == "map" else "center", va="bottom", fontsize=12.5, color=GREY)
            ax.set(ylim=(len(rows) - .4, -.65), xlim=(lo, 1 + .02 * (1 - lo)), xticks=ticks, yticks=range(len(rows)), yticklabels=[q[1] for q in rows])
            ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.set_xlabel(label, fontsize=13)
            ax.set_title(f"{title}: {label.split(' (')[0].lower()}", fontweight="bold", fontsize=16, pad=32)
    fig.tight_layout(rect=(0, .03, 1, 1), h_pad=2, w_pad=3)
    fig.text(.01, .01, "Dot: mean.  Violin: spread over stimuli (top) or V1 pixels (bottom).", fontsize=12, color="#555555")
    stem = a.out / f"{a.prefix}__violins"
    for e in ("svg", "png"):
        fig.savefig(f"{stem}.{e}", dpi=150)
    t = pd.DataFrame(table).round(3); t.to_csv(f"{stem}_means.csv", index=False)
    np.savez_compressed(f"{stem}_values.npz", **{"|".join(k): v for k, v in values.items()})
    print(t.to_string(index=False)); print(f"-> {stem}.svg, .png, _means.csv, _values.npz")


if __name__ == "__main__":
    main()
