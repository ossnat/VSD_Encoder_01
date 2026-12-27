#!/usr/bin/env python3
"""The four models on the poster, one panel drawn at print size (410 mm wide): font sizes are the printed ones.

Real data from fig_model_chain.py (run it first). scripts/py Reports/ISFN_Poster/scripts/fig_poster_models.py
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from src.plotting_colormaps import register_mapgeog
register_mapgeog(); plt.rcParams.update({"font.family": "Helvetica Neue", "svg.fonttype": "none", "mathtext.fontset": "cm"})
P = Path(__file__).resolve().parents[1]; z = np.load(P / "results/model_chain_data.npz")
INK, GREY, LINE = "#191919", "#555555", "#7cc6e0"
W, H = 16.2, 18.05; fig = plt.figure(figsize=(W, H)); asp = z["measured"].shape[0] / z["measured"].shape[1]
hot = dict(cmap="mapgeog", vmin=float(z["lo"]), vmax=float(z["hi"])); div = lambda v: dict(cmap="PuOr_r", vmin=-float(v), vmax=float(v))


def text(x, y, s, size=20, **k): fig.text(x / W, y / H, s, fontsize=size, **{"ha": "center", "va": "center", "color": INK, **k})
def math(x, y, s, size=27, ha="center"):
    # formulas are drawn as outlines, so they look the same in every program
    t = TextPath((0, 0), f"${s}$", size=size); b = t.get_extents(); x0 = x * 72 - {"center": (b.x0 + b.x1) / 2, "left": b.x0, "right": b.x1}[ha]
    fig.add_artist(PathPatch(t, fc=INK, ec="none", transform=Affine2D().translate(x0, y * 72 - .33 * size).scale(1 / 72) + fig.dpi_scale_trans))
def line(x0, y0, x1, y1, **k): fig.add_artist(plt.Line2D([x0 / W, x1 / W], [y0 / H, y1 / H], transform=fig.transFigure, **k))
def panel(cx, cy, w, img, h=None, **k):
    h = w * img.shape[0] / img.shape[1] if h is None else h
    a = fig.add_axes([(cx - w / 2) / W, (cy - h / 2) / H, w / W, h / H]); a.imshow(img, interpolation="nearest", aspect="auto", **k); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set(color="#999999", lw=.7)
    return a
def arrow(x0, x1, y, y1=None): fig.add_artist(FancyArrowPatch((x0 / W, y / H), (x1 / W, (y if y1 is None else y1) / H), arrowstyle="-|>", mutation_scale=22, lw=1.8, color=INK, transform=fig.transFigure))
def act(cx, cy, i, w=1.05, of="feat"):
    m = z[of][i]; panel(cx, cy, w, m, cmap="Greys", vmin=m.min(), vmax=np.percentile(m, 99.7))
def title(y, n, name, line):
    text(.05, y, name, 27, ha="left", weight="bold"); text(4.85, y - .02, line, 21, ha="left", color=GREY)
PX, PW = 14.75, 2.7
def predicted(cy, m): panel(PX, cy, PW, z["pred_" + m], **hot); text(PX, cy - PW * asp / 2 - .2, f"r = {float(z['r_' + m]):.2f}", 20)

RIDGE = r"({0}^\mathsf{{T}}{0} + {1}\mathbf{{I}})^{{-1}}{0}^\mathsf{{T}}{2}"; YH, YB = r"\hat{\mathbf{y}}", r"\bar{\mathbf{y}}"
q = np.nanpercentile; eh = dict(cmap="mapgeog", vmin=q(z["ey"], 2), vmax=q(z["ey"], 99.5))

# the shared start and the target
c = 16.7
panel(1.15, c, 1.8, z["stim"]).plot(0, 0, "+", color="#d62728", ms=17, mew=3, clip_on=False); text(1.15, c + 1.13, "Stimulus", 21, weight="bold")
arrow(2.2, 3.8, c); text(3.0, c + .28, "VGG-16", 20); text(3.0, c - .3, "Frozen", 18, color=GREY)
for i in range(4): act(4.5 + 1.25 * i, c, i, 1.12)
text(9.45, c, "…", 30); text(6.6, c + 1.13, "128 activation maps", 21, weight="bold")
text(11.35, c + .2, "4 models", 21, weight="bold"); arrow(10.1, 12.9, c - .15)
panel(PX, c, PW, z["measured"], **hot); text(PX, c + 1.13, "Measured map", 21, weight="bold")

# 1 average map
title(15.15, 1, "Average map", "Ignores the image: the mean of all training maps"); c = 13.85
for i, k in enumerate((0, 1, 2, 5)): panel(1.15 + 2.2 * i, c, 2.0, z["train"][k], **hot)
text(9.2, c, "…", 30); arrow(9.8, 12.9, c); text(11.3, c + .28, "Mean", 20); math(11.3, c - .42, f"{YH} = {YB}"); text(PX, c + 1.02, "Predicted maps", 21, weight="bold"); predicted(c, "average_map")

# 2 full linear map: real activations of a training stimulus, real weights of one pixel
title(12.3, 2, "Linear", "No retinotopy: every pixel weighs all activations"); c = 10.5
yx, yy, x0, n, s = c + .75, c - .75, 3.75, 12, .36; rng = np.random.default_rng(3); F, G = z["efeat"], z["wf"]
on = np.argwhere(F > np.percentile(F, 80)); off = np.argwhere(F <= np.percentile(F, 80)); at = np.r_[on[rng.choice(len(on), 8, False)], off[rng.choice(len(off), 4, False)]][rng.permutation(n)]
v1 = np.argwhere(np.isfinite(z["ey"])); px = v1[np.linspace(0, len(v1) - 1, n + 2).astype(int)[1:-1]]; hit = 7; px[hit] = z["pixel"][::1]
for i in range(2): act(.62 + 1.12 * i, yx, i, 1.0, of="efeat")
text(2.62, yx, "…", 26); panel(1.25, yy, 2.1, z["ey"], **eh)
for y, a, b in ((yx, 2.95, s / 2), (yy, 2.35, s / 2)):
    for d in (-1, 1): line(a, y + d * .42, x0, y + d * b, color="#999999", lw=1, ls=(0, (3, 3)))
fx = np.array([F[tuple(k)] for k in at]); gx = np.array([G[tuple(k)] for k in at]); yv = np.array([z["ey"][tuple(k)] for k in px])
for i in range(n):
    line(x0 + (i + .5) * s, yx - s / 2, x0 + (hit + .5) * s, yy + s / 2, color=plt.get_cmap("PuOr_r")(.88 if gx[i] > 0 else .12), lw=.8 + 4 * min(1, abs(gx[i]) / np.abs(gx).max()))
    for y, col in ((yx, plt.get_cmap("Greys")(.05 + .85 * min(1, fx[i] / fx.max()))), (yy, plt.get_cmap("mapgeog")(np.clip((yv[i] - eh["vmin"]) / (eh["vmax"] - eh["vmin"]), 0, 1)))):
        me = y == yy and i == hit; fig.add_artist(Rectangle(((x0 + i * s) / W, (y - s / 2) / H), s / W, s / H, transform=fig.transFigure, fc=col, ec="#6a3d9a" if me else INK, lw=3.5 if me else .7, zorder=4 if me else 2))
text(x0, yx + .42, "Activations (", 19, ha="left"); math(x0 + 1.5, yx + .42, r"\mathbf{X}", 21, "left"); text(x0 + 1.73, yx + .42, "), training trials", 19, ha="left")
text(x0, yy - .44, "Measured pixels (", 19, ha="left"); math(x0 + 2.13, yy - .44, r"\mathbf{Y}", 21, "left"); text(x0 + 2.35, yy - .44, ")", 19, ha="left")
text(10.75, yx + .42, "Ridge regression", 21, weight="bold"); math(10.75, yx - .1, r"\mathbf{W} = " + RIDGE.format(r"\mathbf{X}", r"\lambda", r"\mathbf{Y}"))
arrow(8.8, 12.9, c - .15); text(10.75, c - .5, "Prediction", 20); math(10.75, c - .98, YH + r" = \mathbf{x}\mathbf{W} + " + YB); predicted(c, "full_linear_map")

# 3 C+1
title(8.6, 3, "Retinotopic", "Each pixel sees its own image location; all pixels share 128 weights"); c = 7.35
for i in range(2):
    x = .65 + 2.75 * i; act(x, c, i); text(x + .78, c, "×", 24)
    fig.add_artist(Rectangle(((x + 1.05) / W, (c - .27) / H), .54 / W, .54 / H, transform=fig.transFigure, fc=plt.get_cmap("PuOr_r")(.5 + .45 * np.sign(z["w"][i]) * (.3 + .7 * z["size"][i])), ec="#999999", lw=.7))
    math(x + 1.32, c - .52, f"w_{i + 1}", 23); text(x + 1.98, c, "+", 24)
text(5.75, c, "…", 30); arrow(6.1, 6.7, c); panel(7.55, c, 1.45, z["drive"], **div(z["vd"])); text(7.55, c - .95, "Weighted sum", 19, color=GREY); math(7.55, c - 1.36, r"\sum_c\, w_c\,\mathbf{x}_c", 23); arrow(8.4, 9.05, c)
n0, n1 = z["ecc"].shape; a = fig.add_axes([9.1 / W, (c - .87) / H, 3.0 / W, 1.74 / H]); a.axis("off")
a.contour(z["ecc"], levels=[.5, .75, 1, 1.5, 2, 2.5], colors=LINE, linewidths=1.6); a.contour(z["ang"], levels=np.arange(-90, 1, 15), colors="#999999", linewidths=1, linestyles="solid")
a.imshow(np.where(z["seen"], 1.0, np.nan), cmap="Greys", vmin=0, vmax=1, extent=(-.5, n1 - .5, n0 - .5, -.5), interpolation="nearest", zorder=3, aspect="auto"); a.set_xlim(-.5, n1 - .5); a.set_ylim(n0 - .5, -.5)
text(10.6, c - .95, "Schira map (retinotopy)", 19, color=GREY); math(10.6, c - 1.32, r"\mathbf{z}_v = \mathbf{x}\,(S(v))", 23); arrow(12.25, 12.9, c); predicted(c, "C1")
math(.15, c - 1.36, r"\mathbf{w} = " + RIDGE.format(r"\mathbf{Z}", r"\lambda", r"(\mathbf{y} - b)"), 25, "left"); math(PX, c - 1.52, YH + r" = \mathbf{Z}\mathbf{w} + " + YB)

# 4 combined
title(5.1, 4, "Retinotopic + linear", "The retinotopic model, then a linear model for what it misses"); c = 3.9
for x, m, k, l, f in ((2.2, "base", div(z["ve"]), "Retinotopic", r"\mathbf{Z}\mathbf{w}"), (6.3, "rest", div(z["ve"]), "Linear", r"\mathbf{x}\mathbf{U}"), (10.4, "avg", hot, "Average map", YB)):
    panel(x, c, 2.5, z[m], **k); text(x, c - .93, l, 20); math(x, c - 1.28, f)
text(4.25, c, "+", 28); text(8.35, c, "+", 28); arrow(11.9, 12.9, c); predicted(c, "combined"); math(PX, c - 1.38, YH + r" = \mathbf{Z}\mathbf{w} + \mathbf{x}\mathbf{U} + " + YB, 26)
fig.add_artist(Rectangle((0, 0), 1, 2.12 / H, transform=fig.transFigure, fc="#e6f4fa", ec="none", zorder=-1)); c = 1.2
text(.25, c + .5, "Training on", 20, ha="left"); text(.25, c + .16, "the residuals", 20, ha="left", weight="bold"); text(.25, c - .24, "Letter D at a", 18, ha="left", color=GREY); text(.25, c - .53, "training location", 18, ha="left", color=GREY)
res = z["ey"] - z["ep"]
for x, m, l, f, k in ((3.75, z["ey"], "Measured", r"\mathbf{Y}", eh), (6.55, z["ep"], "Retinotopic fit", r"\mathbf{Z}\mathbf{w} + b", eh), (9.35, res, "Residual", r"\mathbf{R}", div(q(np.abs(res), 99.5)))): panel(x, c + .17, 2.0, m, **k); text(x, c - .6, l, 19); math(x, c - .94, f, 23)
text(5.15, c + .17, "−", 28); text(7.95, c + .17, "=", 28); arrow(10.45, 11.15, c + .17); text(13.7, c + .62, "Ridge regression", 20, weight="bold"); math(13.7, c + .12, r"\mathbf{U} = " + RIDGE.format(r"\mathbf{X}", r"\lambda", r"\mathbf{R}"), 25)
fig.savefig(P / "poster/assets/models.svg", dpi=300); fig.savefig(P / "poster/assets/models_preview.png", dpi=100); print("ok")
