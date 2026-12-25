#!/usr/bin/env python3
"""Pilot (25/12): measured vs predicted mean maps of held-out shapes and letters, full linear map and C+1.

Each stimulus was left out of training in every session. Every model gets the fold's average training map as its
per-pixel intercept (as in script 39). Colour scale: one per column, set by the measured map. r: over the fit pixels.

    scripts/py Reports/ISFN_Poster/scripts/fig_pilot_predictions.py
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from src.paths import project_root, resolve_data_path
from src.plotting_colormaps import register_mapgeog

register_mapgeog(); repo = project_root(); rng = np.random.default_rng(0)
RUNS = repo / "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
FIG = repo / "Reports/ISFN_Poster/figures"
MODELS = [("full linear map", "flattened"), ("C+1", "global")]
SH = [("triangle", "triangle_contour_0.8", None), ("vertical bar", "bar_vertical_1", None)]
LET = lambda s: [(f"letter {c}", f"letter_{c}_1", s) for c in "ADFN"]
px = np.load(RUNS / "global__pilot-loo-all/fit_pixels.npy"); rr, cc = np.nonzero(px)
box = slice(rr.min() - 2, rr.max() + 3), slice(cc.min() - 2, cc.max() + 3)
d = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046/manifest.parquet", repo)).set_index("trial_global_id")
cor = lambda a, b: np.corrcoef(a, b)[0, 1]

def column(stem, session):
    z = {k: np.load(RUNS / f"{k}__pilot-loo-all/predictions/stimulus__{stem}.npz") for _, k in MODELS}
    a = z["global"]; k = np.ones(len(a["y"]), bool) if session is None else a["date"] == session
    Y = a["y"][k].astype(float); avg = a["y_train_mean"].astype(float); m = Y.mean(0); h = []
    for _ in range(200):
        p = rng.permutation(len(Y)); q = len(p) // 2; h.append(cor(Y[p[:q]].mean(0), Y[p[q:]].mean(0)))
    h = np.mean(h); out = dict(n=int(k.sum()), measured=m, average=avg, ceiling=np.sqrt(max(2 * h / (1 + h), 0)), r_average=cor(m, avg))
    for _, key in MODELS:
        v = z[key]["yhat"][k].astype(float).mean(0) - z[key]["yhat_train_mean"] + avg
        out |= {key: v, f"r_{key}": cor(m, v), f"s_{key}": cor(m - avg, v - avg)}
    out["image"] = plt.imread(resolve_data_path(d.loc[a["trial_global_id"][k][0]].image_path, repo))
    return out

def draw(cols, path):
    D = [column(s, e) for _, s, e in cols]; n = len(D); ims = [c["image"][..., 0] if c["image"].ndim == 3 else c["image"] for c in D]
    on = np.any([np.abs(i - i[0, 0]) > .02 for i in ims], 0); y, x = np.nonzero(on); half = max(np.ptp(y), np.ptp(x)) // 2 + 8; cy, cx = (y.min() + y.max()) // 2, (x.min() + x.max()) // 2
    rows = ["stimulus", "measured", "full linear\nmap", "C+1"]; keys = [None, "measured"] + [k for _, k in MODELS]
    fig, ax = plt.subplots(4, n, figsize=(2.15 * n + .9, 8.1), squeeze=False, gridspec_kw=dict(height_ratios=[1.45, 1, 1, 1]))
    for j, ((name, _, sess), c) in enumerate(zip(cols, D)):
        f = lambda v: (v - 1) * 1e3; lo, hi = np.percentile(f(c["measured"]), [1, 99.5])
        for i, key in enumerate(keys):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
            if j == 0: a.set_ylabel(rows[i], fontsize=15)
            if key is None:
                a.imshow(ims[j][max(cy - half, 0):cy + half, max(cx - half, 0):cx + half], cmap="gray", vmin=0, vmax=1)
                a.set_title(name + (f"\n{sess}" if sess else "\nall sessions"), fontsize=14); continue
            m = np.full(px.shape, np.nan); m[px] = f(c[key]); im = a.imshow(m[box], cmap="mapgeog", vmin=lo, vmax=hi, interpolation="nearest")
            a.set_title(f"{c['n']} trials" if key == "measured" else f"r = {c['r_' + key]:.2f}", fontsize=13)
            if key == "measured":
                b = fig.colorbar(im, ax=a, orientation="horizontal", fraction=.05, pad=.03); b.set_ticks([lo, hi]); b.set_ticklabels([f"{lo + 0:.1f}".replace("-0.0", "0.0"), f"{hi:.1f}"]); b.ax.tick_params(labelsize=10, length=0); b.ax.get_xticklabels()[0].set_ha('left'); b.ax.get_xticklabels()[1].set_ha('right')
            else: fig.colorbar(im, ax=a, orientation="horizontal", fraction=.05, pad=.03).ax.set_visible(False)
    fig.subplots_adjust(left=.075, right=.99, top=.91, bottom=.02, wspace=.06, hspace=.2); fig.savefig(path, dpi=130); plt.close(fig)
    return [dict(stimulus=a, session=e or "all", **{k: v for k, v in c.items() if np.ndim(v) == 0}) for (a, _, e), c in zip(cols, D)]

t = draw(SH + LET("201118d"), FIG / "pilot_predictions__shapes_and_201118d.png")
t += draw(LET("201118a") + LET("201118c"), FIG / "pilot_predictions__letters_201118a_201118c.png")
t = pd.DataFrame(t).round(2); t.to_csv(FIG / "pilot_predictions__scores.csv", index=False); print(t.to_string(index=False))
