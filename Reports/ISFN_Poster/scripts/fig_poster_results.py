#!/usr/bin/env python3
"""Poster results, two questions, the four models in chain order: maps (figures/*.png) and scores (graphs/*.svg).

  result1_new_stimulus  held-out shapes and letters, at places seen in training (15 stimuli)
  result2_new_place     letters of one session, predicted from shapes and the letters of the two other sessions
Example columns are fixed by category, not chosen by score; every stimulus is in final*__*.png.

    scripts/py Reports/ISFN_Poster/scripts/fig_poster_results.py
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from final_common import MODELS, REPO, SETS, folder, load
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.paths import resolve_data_path
from src.plotting_colormaps import register_mapgeog
register_mapgeog(); plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "font.size": 14})
INK, GREY, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"average map": "#9a9a9a", "full linear map": "#f47230", "C+1": "#00b894", "combined": "#257de0"}
LABEL = {"average map": "Average map", "full linear map": "Full linear map", "C+1": "C+1", "combined": "Combined"}
OUT = REPO / "Reports/ISFN_Poster"
RESULTS = {
    "result1_new_stimulus": dict(set="new shape", kind="all", cols=[("bar_vertical_1", "Bar"), ("triangle_contour_0.8", "Triangle"), ("circle_contour_0.6", "Circle"),
                                 ("filled_circle_0.6", "Disc"), ("letter_D_1@201118d", "Letter D"), ("letter_N_1@201118d", "Letter N")], unit="15 stimuli (9 shapes, 6 letters)"),
    "result2_new_place": dict(set="new location", kind="letters", cols=[(f"letter_{c}_1@{s}", f"{c}, place {i}") for i, s in enumerate(("201118a", "201118c", "201118d"), 1) for c in "DN"], unit="6 letters, each at 3 places")}


def maps(name, q, pre, man):
    whole = np.load(folder("mean_map", "new-shape", pre) / "fit_pixels.npy"); v1 = np.load(folder("global", "new-shape", pre) / "fit_pixels.npy"); in1 = v1[whole]; D = {}
    for m in COLOR:
        for t in SETS[q["set"]]:
            for f in load(MODELS[m], t, pre, whole):
                for c, _ in q["cols"]:
                    k = f["cond"] == c
                    if k.any(): D[m, c] = f["y"][k].mean(0), f["avg"], np.nan_to_num(f["add"][k].mean(0)), f["trial"][k]
    rr, cc = np.nonzero(whole); box = slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3)
    w, asp = 2.1, (box[0].stop - box[0].start) / (box[1].stop - box[1].start); hr = [w * .72] + [w * asp + .3] * 5
    fig, ax = plt.subplots(6, 6, figsize=(6 * w + 1.7, sum(hr) + .5), gridspec_kw=dict(height_ratios=hr))
    for j, (c, title) in enumerate(q["cols"]):
        y, avg, _, tr = D["average map", c]; paths = [man.image_path[t] for t in tr]; paths = [p for p in paths if "white" not in p and "rgb249" not in p] or paths
        g = plt.imread(resolve_data_path(max(set(paths), key=paths.count), REPO)); g = g[..., 0] if g.ndim == 3 else g
        n = int(g.shape[0] * 2.4 / 6); ax[0, j].imshow(g[:n, :n], cmap="gray", vmin=0, vmax=1); ax[0, j].plot(0, 0, "+", color="#d62728", ms=11, mew=2, clip_on=False); ax[0, j].set_title(title, fontsize=17, pad=8)
        lo, hi = np.percentile(y[in1], [1, 99.5])
        for i, m in enumerate(["measured", *COLOR], 1):
            v = y if m == "measured" else avg + D[m, c][2]; z = np.full(whole.shape, np.nan); z[whole] = v
            ax[i, j].imshow(z[box], cmap="mapgeog", vmin=lo, vmax=hi, interpolation="nearest"); ax[i, j].contour(np.where(whole, v1.astype(float), np.nan)[box], [.5], colors="red", linewidths=1.6)
            if m != "measured": ax[i, j].set_title(f"r = {np.corrcoef(y[in1], v[in1])[0, 1]:.2f}", fontsize=13, pad=3)
        for x in ax[:, j]: x.set_xticks([]); x.set_yticks([]); [s.set_visible(False) for s in x.spines.values()]
    for x, l in zip(ax[:, 0], ["Stimulus", "Measured", "Average\nmap", "Full linear\nmap", "C+1", "Combined"]): x.set_ylabel(l, fontsize=16, rotation=0, ha="right", va="center", labelpad=12)
    fig.tight_layout(h_pad=.35, w_pad=.35); fig.savefig(OUT / "figures" / f"{name}__maps.png", dpi=200); plt.close(fig)


def scores(name, q, pre):
    per = pd.read_csv(OUT / f"results/{pre}__per_condition.csv"); per = per[per.set == q["set"]].assign(stim=lambda d: d.condition.str.split("@").str[0])
    t = per.pivot_table(index="stim", columns="model", values="map_r"); s = pd.read_csv(OUT / f"results/{pre}__scores.csv"); s = s[(s.set == q["set"]) & (s.kind == q["kind"])].set_index("model").pixel_r
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9)); jit = np.random.default_rng(0).uniform(-.09, .09, len(t)); rows = []
    for a, val, title, top in ((ax[0], t.mean(), "Map similarity (r)", 1.0), (ax[1], s, "Per-pixel score (r)", .7)):
        for i, m in enumerate(COLOR):
            v = 0.0 if a is ax[1] and m == "average map" else val[m]; a.bar(i, v, width=.42, color=COLOR[m], zorder=2)
            a.text(i + (.26 if a is ax[0] else 0), v + top * .02, f"{v:.2f}", ha="left" if a is ax[0] else "center", va="bottom", fontsize=15, color=INK, weight="bold")
            rows.append(dict(result=name, score=title, model=m, value=v))
        if a is ax[0]:
            for i, m in enumerate(COLOR): a.scatter(i + jit, t[m], s=34, color=INK, alpha=.55, edgecolor="white", linewidth=.8, zorder=3)
        c = t["ceiling"].mean() if a is ax[0] else s["ceiling"]; a.axhline(c, color=GREY, lw=1.5, ls=(0, (6, 4)), zorder=1); a.text(-.45, c + top * .012, f"noise ceiling {c:.2f}", ha="left", va="bottom", fontsize=13, color=GREY); rows.append(dict(result=name, score=title, model="ceiling", value=c))
        lo = min(-.05, float(t[list(COLOR)].min().min()) - .05) if a is ax[0] else 0
        a.set_ylim(lo, top * 1.06); a.set_xlim(-.5, 3.6); a.set_xticks(range(4), ["Average\nmap", "Full linear\nmap", "C+1", "Combined"], fontsize=14); a.set_title(title, fontsize=17, weight="bold", loc="left", pad=12)
        a.yaxis.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.axhline(0, color=GREY, lw=1); a.tick_params(length=0, colors=GREY); [k.set_color(INK) for k in a.get_xticklabels()]; [x.set_visible(False) for x in a.spines.values()]
    ax[0].text(0, -.24, f"Dots: {q['unit']}", transform=ax[0].transAxes, fontsize=12, color=GREY); ax[1].text(0, -.24, "The average map is the zero line of this score", transform=ax[1].transAxes, fontsize=12, color=GREY)
    fig.tight_layout(w_pad=3); fig.savefig(OUT / "graphs" / f"{name}__scores.svg"); fig.savefig(OUT / "graphs" / f"{name}__scores.png", dpi=200); plt.close(fig); return rows


pre = load_agreed()["run_prefix"]; require_agreed(pre)
man = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)).set_index("trial_global_id"); rows = []
for name, q in RESULTS.items(): maps(name, q, pre, man); rows += scores(name, q, pre)
r = pd.DataFrame(rows).round(3); r.to_csv(OUT / f"results/{pre}__poster_graphs.csv", index=False); print(r.to_string(index=False))
