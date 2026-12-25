#!/usr/bin/env python3
"""Poster figure: the shared-weights model (C + 1) step by step, from one held-out stimulus to its predicted VSD map.

Everything drawn is real data: the rendered stimulus, VGG-16 block2 activation maps, the fold's weights, the weighted
sum, its Schira projection and the measured map. Weighting before the Schira step equals the pipeline's order (warp, then
weight) because both steps are linear and the weights are the same at every pixel; the script checks this against the
saved prediction. The last step adds the average training map (the shared intercept every model gets).

    scripts/py Reports/ISFN_Poster/scripts/fig_model_shared_weights.py [--fold triangle_contour_0.8 --uid ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from PIL import Image

from src.paths import project_root
from src.plotting_colormaps import register_mapgeog
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.warp_features import warp_feature_map

plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "font.size": 11})
REPO = project_root()
DATA = REPO.parent / "Data/VSD_Encoder_01"
RUNS = REPO / "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
LUT = REPO / ("experiments/schira_and_reg_revised/lut/"
              "lut__set-revised_201118__anchor-201118a__vsd-100x100__canvas-210__input-224.npz")
OUT = REPO / "Reports/ISFN_Poster/figures"
INK, GREY, TEAL = "#1b1b1b", "#6b7280", "#1f7a8c"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="global__final-loo",
                    help="run folder; its first stage (yhat_base) is the C+1 model when present")
    ap.add_argument("--fold", default="triangle_contour_0.8")
    ap.add_argument("--uid", default="triangle_contour__black__d0.8__x0.6_y-0.75__bg128")
    ap.add_argument("--name", default="model_shared_weights__triangle")
    a = ap.parse_args()

    z = np.load(RUNS / a.run / "predictions" / f"stimulus__{a.fold}.npz", allow_pickle=True)
    px = np.load(RUNS / a.run / "fit_pixels.npy")
    base = "yhat_base" in z.files
    yhat = z["yhat_base" if base else "yhat"][0].astype(float)
    yhat_tm = z["yhat_base_train_mean" if base else "yhat_train_mean"].astype(float)
    m_train, measured = z["y_train_mean"].astype(float), z["y"].mean(0).astype(float)
    feat = np.load(DATA / "DL_features_stimuli/gandalf/vgg16_imagenet/block2/maps_by_uid" / f"{a.uid}.npy")
    stim = np.array(Image.open(DATA / "stimuli/gandalf/library" / f"{a.uid}.png").convert("RGB"))
    lut = SchiraLUT.load(LUT)

    # weights on the raw feature scale: saved by script 35, or recovered exactly from the prediction (P > C + 1)
    wf = RUNS / a.run / "weights" / f"stimulus__{a.fold}.npz"
    warped = warp_feature_map(feat, lut)[:, px].T.astype(float)
    if wf.is_file():
        s = np.load(wf)
        w = s["w"] / s["feature_scale"]
        b = float(s["intercept"] - (s["feature_mean"] * w).sum())
    else:
        sd = np.where(warped.std(0) > 0, warped.std(0), 1.0)
        sol = np.linalg.lstsq(np.c_[warped / sd, np.ones(len(warped))], yhat, rcond=1e-9)[0]
        w, b = sol[:-1] / sd, sol[-1]
    drive = np.tensordot(w, feat, 1)
    projected = warp_feature_map(drive[None].astype(np.float64), lut)[0][px] + b
    err = np.abs(projected - yhat).max() / yhat.std()
    print(f"weight-then-project vs saved prediction: max difference {err:.1e} s.d.")
    assert err < 0.01
    final = yhat - yhat_tm + m_train
    r = np.corrcoef(final, measured)[0, 1]
    print(f"r with the measured map {r:.2f}")

    # channels to draw: strongest, mutually distinct activation maps
    energy = feat.reshape(len(feat), -1).std(1)
    unit = [f.ravel() / (np.linalg.norm(f) + 1e-9) for f in feat]
    pick: list[int] = []
    for c in np.argsort(-energy):
        if all(unit[c] @ unit[p] < 0.85 for p in pick):
            pick.append(int(c))
        if len(pick) == 5:
            break

    # crop every image-space panel to the same field of view: the 2.2 deg next to fixation
    deg = 2.2
    crop_s = int(round(deg * stim.shape[0] / 6)); crop_f = int(round(deg * feat.shape[1] / 6))
    mapgeog = register_mapgeog() or plt.get_cmap("mapgeog")
    rr, cc = np.nonzero(px)
    box = (slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3))

    def cortex(v):
        m = np.full(px.shape, np.nan); m[px] = v
        return m[box]

    W, H = 17.0, 4.6
    fig = plt.figure(figsize=(W, H))

    def panel(x, y, w_, h_, img, **kw):
        ax = fig.add_axes([x / W, y / H, w_ / W, h_ / H])
        ax.imshow(img, interpolation="nearest", **kw)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set(color=GREY, lw=0.6)
        return ax

    def text(x, y, s, **kw):
        fig.text(x / W, y / H, s, **{"ha": "center", "va": "center", "color": INK, **kw})

    def arrow(x0, x1, y, label=""):
        fig.add_artist(FancyArrowPatch((x0 / W, y / H), (x1 / W, y / H), arrowstyle="-|>", mutation_scale=15,
                                       lw=1.5, color=INK, transform=fig.transFigure))
        if label:
            text((x0 + x1) / 2, y + 0.24, label, fontsize=9.5, color=TEAL)

    mid = 2.15
    head = 4.25
    # 1 stimulus
    ax = panel(0.25, mid - 0.8, 1.6, 1.6, stim[:crop_s, :crop_s])
    ax.plot(0, 0, "+", color="#d62728", ms=12, mew=2.2, clip_on=False)
    text(1.05, head, "Stimulus", weight="bold", fontsize=13)
    arrow(1.95, 2.75, mid, "VGG-16")
    # 2 activation maps (stack) with 3 weights
    x0 = 2.95
    ys = np.array([3.28, 2.62, 1.96, 1.30, 0.32])
    scale = np.abs(w * feat.reshape(len(feat), -1).std(1)); order = np.argsort(np.argsort(scale)) / (len(scale) - 1)
    for k, (c, y) in enumerate(zip(pick, ys)):
        f = feat[c, :crop_f, :crop_f]
        panel(x0, y - 0.29, 0.58, 0.58, f, cmap="Greys", vmin=f.min(), vmax=np.percentile(f, 99.7))
        text(x0 + 0.84, y, "×", fontsize=13)
        sq = Rectangle(((x0 + 1.03) / W, (y - 0.17) / H), 0.34 / W, 0.34 / H, transform=fig.transFigure,
                       fc=plt.get_cmap("PuOr_r")(0.5 + 0.45 * np.sign(w[c]) * (0.3 + 0.7 * order[c])), ec=GREY, lw=0.6)
        fig.add_artist(sq)
        text(x0 + 1.62, y, f"$w_{{{k + 1 if k < 4 else 'C'}}}$", fontsize=12)
    for dx in (0.29, 1.2):
        for dy in (-0.09, 0.0, 0.09):
            fig.add_artist(Ellipse(((x0 + dx) / W, (0.79 + dy) / H), 0.045 / W, 0.045 / H, transform=fig.transFigure,
                                   fc=INK, ec="none"))
    text(x0 + 0.9, head, f"{len(feat)} activation maps × weights", weight="bold", fontsize=13)
    text(x0 + 0.9, 3.88, "one weight per map, the same for every pixel", fontsize=9.5, color=GREY)
    arrow(5.0, 5.7, mid, "sum")
    # 4 weighted sum
    # colour scale from the area the stimulus covers; the image border (padding artefact, not imaged) may saturate
    d = drive - np.median(drive); v = np.percentile(np.abs(d[2:crop_f, 2:crop_f]), 99.5)
    panel(5.85, mid - 0.8, 1.6, 1.6, d[:crop_f, :crop_f], cmap="PuOr_r", vmin=-v, vmax=v)
    text(6.65, head, "Weighted sum", weight="bold", fontsize=13)
    text(6.65, 3.88, "still in image coordinates", fontsize=9.5, color=GREY)
    arrow(7.55, 8.15, mid)
    # 5 Schira map
    ax = fig.add_axes([8.2 / W, (mid - 0.75) / H, 2.1 / W, 1.5 / H]); ax.axis("off"); ax.set_aspect("equal")
    x, y_ = lut.x_deg, lut.y_deg
    ecc = np.where(lut.valid, np.hypot(x, y_), np.nan)[box]; ang = np.where(lut.valid, np.degrees(np.arctan2(y_, x)), np.nan)[box]
    ax.contour(ecc, levels=[0.5, 0.75, 1, 1.5, 2, 2.5], colors=TEAL, linewidths=1.2)
    ax.contour(ang, levels=np.arange(-90, 1, 15), colors=GREY, linewidths=0.8)
    ax.invert_yaxis()
    text(9.25, head, "Schira map", weight="bold", fontsize=13)
    text(9.25, 3.88, "visual field → V1, fixed", fontsize=9.5, color=GREY)
    arrow(10.4, 11.0, mid)
    # 6 projection, + average map, prediction | measured
    asp = cortex(yhat).shape[0] / cortex(yhat).shape[1]
    pw = 1.75
    evoked = yhat - yhat_tm
    ve = np.percentile(np.abs(evoked), 99.5)
    panel(11.1, mid + 0.12, pw, pw * asp, cortex(evoked), cmap="PuOr_r", vmin=-ve, vmax=ve)
    text(11.1 + pw / 2, mid + 0.12 + pw * asp + 0.16, "projected on V1", fontsize=9.5, color=GREY)
    text(11.1 + pw / 2, mid - 0.06, "+", fontsize=15)
    lo, hi = np.percentile(measured, [2, 99.5])
    panel(11.1, mid - 0.25 - pw * asp, pw, pw * asp, cortex(m_train), cmap=mapgeog, vmin=lo, vmax=hi)
    text(11.1 + pw / 2, mid - 0.42 - pw * asp, "average training map", fontsize=9.5, color=GREY)
    arrow(12.95, 13.4, mid)
    pw = 1.65
    for x1, m, t in ((13.5, final, "Predicted VSD"), (15.25, measured, "Measured VSD")):
        panel(x1, mid - pw * asp / 2, pw, pw * asp, cortex(m), cmap=mapgeog, vmin=lo, vmax=hi)
        text(x1 + pw / 2, head, t, weight="bold", fontsize=13)
    text(13.5 + pw / 2, mid - pw * asp / 2 - 0.2, f"r = {r:.2f}", fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{a.name}.svg"); fig.savefig(OUT / f"{a.name}.png", dpi=300)
    print("wrote", OUT / a.name)


if __name__ == "__main__":
    main()
