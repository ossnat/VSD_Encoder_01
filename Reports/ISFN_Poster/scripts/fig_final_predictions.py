#!/usr/bin/env python3
"""Measured vs predicted mean maps of held-out stimuli, two versions.

  with_average   training average + what the model adds, over the whole mask. Red line: edge of the V1 area
                 (vertical meridian at the top); only the V1 side is scored (r). Where a model makes no prediction the average is shown.
  added_only     the average subtracted from measured and predicted, V1 evaluation area only.

    scripts/py Reports/ISFN_Poster/scripts/fig_final_predictions.py --prefix final7
"""
import argparse, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from final_common import MODELS, REPO, SHAPES, folder, load, v1_area
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.paths import resolve_data_path
from src.plotting_colormaps import register_mapgeog

register_mapgeog(); r = lambda a, b: np.corrcoef(a, b)[0, 1]
ROWS = {"average map": "average\nmap", "full linear map": "full linear\nmap", "pixel-wise": "pixel-wise", "C+1": "C+1",
        "C+1 + learned Schira": "C+1 +\nlearned Schira", "combined": "combined", "all-in": "all-in", "gain": "gain"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default=load_agreed()["run_prefix"])
    ap.add_argument("--allow-old-rules", action="store_true", help="look at older runs anyway; output files are marked NOT-AGREED")
    a = ap.parse_args(); mark = require_agreed(a.prefix, allow_old=a.allow_old_rules); tag = "new-shape"
    v1 = v1_area(a.prefix); whole = np.load(folder("mean_map", tag, a.prefix) / "fit_pixels.npy") | v1; in1 = v1[whole]
    have = [m for m in MODELS if (folder(MODELS[m], tag, a.prefix) / "summary.json").exists()]
    D = {}                                        # model -> condition -> (measured, average, added) on the whole area
    for m in have:
        D[m] = {}
        for f in load(MODELS[m], tag, a.prefix, whole):
            for c in np.unique(f["cond"]):
                k = f["cond"] == c; D[m][c] = (f["y"][k].mean(0), f["avg"], f["add"][k].mean(0), int(k.sum()))
    p = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)).set_index("trial_global_id")
    img = {}
    for f in load("mean_map", tag, a.prefix):
        for c in np.unique(f["cond"]):
            q = [p.image_path[t] for t in f["trial"][f["cond"] == c]]; q = [x for x in q if "black" in x or "letter" in x or "rgb0" in x] or q
            g = plt.imread(resolve_data_path(max(set(q), key=q.count), REPO)); img[c] = g[..., 0] if g.ndim == 3 else g
    rr, cc = np.nonzero(whole); box = slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3)
    r1, c1 = np.nonzero(v1); box1 = slice(max(r1.min() - 2, 0), r1.max() + 3), slice(max(c1.min() - 2, 0), c1.max() + 3)
    figs = {"shapes": [(c, n) for c, n in SHAPES.items()]}
    for s in ("201118a", "201118c", "201118d"): figs[f"letters_{s}"] = [(f"letter_{L}_1@{s}", f"{L}") for L in "ADFGLN"]
    out = REPO / "Reports/ISFN_Poster/figures"
    for name, cols in figs.items():
        for ver in ("with_average", "added_only"):
            ms = [m for m in have if not (ver == "added_only" and m == "average map")]; bx = box if ver == "with_average" else box1
            asp = (bx[0].stop - bx[0].start) / (bx[1].stop - bx[1].start); w = 1.85
            hr = [w * .8, *[w * asp + .26] * (len(ms) + 1)]
            fig, ax = plt.subplots(len(ms) + 2, len(cols), figsize=(w * len(cols) + 1.3, sum(hr) + .7), gridspec_kw=dict(height_ratios=hr), squeeze=False)
            for j, (c, n) in enumerate(cols):
                Y, avg, _, k = D["average map"][c]; full = lambda v: (v - 1) * 1e3 if ver == "with_average" else (v - avg) * 1e3
                ref = full(Y)[in1]; lim = dict(zip(("vmin", "vmax"), np.nanpercentile(ref, [1, 99.5]))) if ver == "with_average" else dict(vmin=-(h := np.nanpercentile(np.abs(ref), 99)), vmax=h)
                ax[0, j].imshow(img[c][5:75, :70] if name == "shapes" else img[c][5:85, 5:85], cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(n, fontsize=14)
                for i, m in enumerate(["measured", *ms], 1):
                    if m == "measured": v, t = Y, f"{k} trials"
                    else:
                        y_m, av, add, _ = D[m][c]; add = np.where(np.isfinite(add), add, 0); v = avg + add
                        t = f"r = {r(Y[in1], v[in1]):.2f}" if ver == "with_average" else f"r = {r((Y - avg)[in1], add[in1]):.2f}"
                    z = np.full(whole.shape, np.nan); z[whole] = full(v)
                    if ver == "added_only": z[~v1] = np.nan
                    ax[i, j].imshow(z[bx], cmap="mapgeog" if ver == "with_average" else "RdBu_r", interpolation="nearest", **lim); ax[i, j].set_title(t, fontsize=11, pad=3)
                    if ver == "with_average": ax[i, j].contour(np.where(whole, v1.astype(float), np.nan)[bx], [.5], colors="red", linewidths=1.8)
                for q in ax[:, j]: q.set_xticks([]); q.set_yticks([]); [s.set_visible(False) for s in q.spines.values()]
            for q, l in zip(ax[:, 0], ["stimulus", "measured", *[ROWS[m] for m in ms]]): q.set_ylabel(l, fontsize=12)
            fig.tight_layout(h_pad=.3, w_pad=.3); fig.savefig(out / f"{a.prefix}{mark}__{name}__{ver}.png", dpi=120); plt.close(fig)
    print("models:", have)
if __name__ == "__main__": main()
