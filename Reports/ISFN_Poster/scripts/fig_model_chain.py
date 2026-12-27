#!/usr/bin/env python3
"""Poster figure: the four models step by step on one held-out stimulus: average map, full linear map, C+1, combined.

Everything drawn is real: the stimulus, the activation maps of the frozen VGG-16 (block 2), the weights fitted without
this stimulus, and the measured and predicted maps (agreed runs). The full linear weights are recomputed from the
training trials with the run's penalty and checked against its saved prediction. r is on the V1 pixels only.

    scripts/py Reports/ISFN_Poster/scripts/fig_model_chain.py [--stim letter_D_1 --session 201118d --test new-location]

--test new-location: the letters of --session are left out (the model saw the letter at the two other places).
--test new-shape: --stim is left out in every session.
"""
import argparse, importlib, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, yaml
from scipy.ndimage import map_coordinates
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from final_common import REPO, folder
from src.evaluation.agreed_settings import load_agreed, require_agreed
from src.paths import resolve_data_path
from src.plotting_colormaps import register_mapgeog
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.readouts import _dual_all_alphas, _gram, _standardize_flat
from src.schira_encoding.warp_features import warp_feature_map
from src.stimuli.identity import attach_stimulus_ids
m35 = importlib.import_module("35_run_readout_loo")
register_mapgeog()
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "font.size": 12})
INK, GREY, TEAL = "#191919", "#666666", "#1f7a8c"
W, H, MID, HEAD = 17.0, 4.5, 2.1, 4.2
OUT = REPO / "Reports/ISFN_Poster"


class Row:
    """One model = one strip of 17 x 4.5 inch, same columns in every strip."""
    def __init__(self, title, line, dy=0.0):
        self.f = plt.figure(figsize=(W, H + .55 + dy))
        self.h = H + .55 + dy; self.dy = dy
        self.text(.25, H + .3, title, ha="left", weight="bold", fontsize=20); self.text(3.6, H + .3, line, ha="left", fontsize=14, color=GREY)
    def text(self, x, y, s, **k): self.f.text(x / W, (y + self.dy) / self.h, s, **{"ha": "center", "va": "center", "color": INK, **k})
    def panel(self, x, y, w, h, img, **k):
        a = self.f.add_axes([x / W, (y + self.dy) / self.h, w / W, h / self.h]); a.imshow(img, interpolation="nearest", **k); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set(color=GREY, lw=.6)
        return a
    def arrow(self, x0, x1, y, label="", y1=None):
        self.f.add_artist(FancyArrowPatch((x0 / W, (y + self.dy) / self.h), (x1 / W, ((y if y1 is None else y1) + self.dy) / self.h), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=INK, transform=self.f.transFigure))
        if label: self.text((x0 + x1) / 2, y + .24, label, fontsize=11, color=TEAL)
    def dots(self, x, y):
        for d in (-.09, 0, .09): self.f.add_artist(Ellipse((x / W, (y + d + self.dy) / self.h), .045 / W, .045 / self.h, transform=self.f.transFigure, fc=INK, ec="none"))
    def save(self, name):
        for d, e in (("graphs", "svg"), ("figures", "png")): self.f.savefig(OUT / d / f"{name}.{e}", dpi=220)
        plt.close(self.f)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stim", default="letter_D_1"); ap.add_argument("--session", default="201118d")
    ap.add_argument("--test", choices=("new-location", "new-shape"), default="new-location"); a = ap.parse_args()
    ag = load_agreed(); pre = ag["run_prefix"]; require_agreed(pre); place = a.test == "new-location"
    tag, fold = (f"new-location-{a.session}", f"group__letters-{a.session}") if place else ("new-shape", f"stimulus__{a.stim}")
    man = attach_stimulus_ids(pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)), "contrast")
    v1 = np.load(folder("global", tag, pre) / "fit_pixels.npy")
    def run(key):
        z = np.load(folder(key, tag, pre) / "predictions" / f"{fold}.npz"); at = v1[np.load(folder(key, tag, pre) / "fit_pixels.npy")]; k = (z["date"].astype(str) == a.session) & (z["stimulus_id"].astype(str) == a.stim)
        g = lambda n: z[n][..., at].astype(float) if n in z.files else None
        return dict(y=g("y")[k].mean(0), avg=g("y_train_mean"), add=g("yhat")[k].mean(0) - g("yhat_train_mean"), yhat=g("yhat")[k][0], tid=z["trial_global_id"][k],
                    base=None if "yhat_base" not in z.files else g("yhat_base")[k].mean(0) - g("yhat_base_train_mean"))
    R = {m: run(ag["models"][m]) for m in ("average map", "full linear map", "C+1", "combined")}
    y, avg = R["C+1"]["y"], R["C+1"]["avg"]; r = {m: np.corrcoef(y, avg + q["add"])[0, 1] for m, q in R.items()}; print({m: round(v, 2) for m, v in r.items()})
    row = man.set_index("trial_global_id").loc[R["C+1"]["tid"][0]]; uid = Path(row.image_path).stem
    stim = np.array(Image.open(resolve_data_path(row.image_path, REPO)).convert("RGB"))
    cfg = yaml.safe_load((REPO / ag["run"]["config"]).read_text()); FK = dict(features_root=resolve_data_path(cfg["paths"]["dl_features_stimuli_root"], REPO), monkey="gandalf", slug="vgg16_imagenet", layer="block2")
    one = pd.DataFrame([row]).reset_index(drop=True); feat = m35.flat_features(one, **FK)[0].reshape(128, 56, 56)
    lut = SchiraLUT.load(REPO / "experiments/schira_and_reg_revised/lut/lut__set-revised_201118__anchor-201118a__vsd-100x100__canvas-210__input-224.npz")

    # C+1 weights on the raw features, checked against the saved prediction
    s = np.load(folder("global", tag, pre) / "weights" / f"{fold}.npz"); w = s["w"] / s["feature_scale"]; b = float(s["intercept"] - (s["feature_mean"] * w).sum())
    drive = np.tensordot(w, feat, 1); check = warp_feature_map(drive[None].astype(float), lut)[0][v1] + b
    assert np.abs(check - R["C+1"]["yhat"]).max() < .01 * R["C+1"]["yhat"].std()

    # full linear weights of one example pixel (the strongest measured V1 pixel), from the training trials
    out = man.stimulus_id.str.startswith("letter") & (man.date.astype(str) == a.session) if place else man.stimulus_id == a.stim
    tr = man[~out & man.trial_global_id.isin(m35.balanced_trials(man, ag["run"]["max_train_trials"], ag["run"]["cap_only"]))].reset_index(drop=True)
    rr, cc = np.nonzero(v1); v = int(np.argmax(y))
    T = dict(repo=REPO, register_root=resolve_data_path(cfg["paths"]["session_register_root"], REPO), anchor="201118a", monkey="gandalf", spatial=(100, 100), cache={})
    Y = m35.registered_targets(tr, **T)[:, rr, cc].astype(float); X = m35.flat_features(tr, **FK); mu, sd = _standardize_flat(X, 128)
    fl = pd.read_csv(folder("flattened", tag, pre) / "folds.csv").set_index("fold_id").loc[fold]; alpha = float(str(fl.alpha).split()[-1])
    dual = _dual_all_alphas(_gram(X, X), Y - Y.mean(0), [alpha])[0]
    xt = ((feat.ravel() - mu) / sd).astype(np.float32); full = _gram(xt[None], X)[0] @ dual
    print("full linear refit vs run: max difference in s.d.", np.abs(full - R["full linear map"]["add"]).max() / full.std()); assert np.abs(full - R["full linear map"]["add"]).max() < .02 * full.std()
    wf = ((X.T @ dual[:, v].astype(np.float32)) / sd).reshape(128, 56, 56); del X

    energy = feat.reshape(128, -1).std(1); unit = feat.reshape(128, -1) / (np.linalg.norm(feat.reshape(128, -1), axis=1, keepdims=True) + 1e-9); pick = []
    for c in np.argsort(-energy):
        if all(unit[c] @ unit[q] < .85 for q in pick): pick.append(int(c))
        if len(pick) == 5: break
    cs, cf = int(round(2.2 * stim.shape[0] / 6)), int(round(2.2 * 56 / 6))
    box = slice(max(rr.min() - 2, 0), rr.max() + 3), slice(max(cc.min() - 2, 0), cc.max() + 3)
    def cortex(q): m = np.full(v1.shape, np.nan); m[v1] = q; return m[box]
    asp = cortex(y).shape[0] / cortex(y).shape[1]; lo, hi = np.percentile(y, [2, 99.5]); hot = dict(cmap="mapgeog", vmin=lo, vmax=hi)
    ve = np.percentile(np.abs(np.r_[R["C+1"]["add"], R["full linear map"]["add"], R["combined"]["add"]]), 99.5); div = dict(cmap="PuOr_r", vmin=-ve, vmax=ve)
    ys = [3.27, 2.63, 1.99, 1.35, .38]

    def start(f, weights):
        ax = f.panel(.25, MID - .8, 1.6, 1.6, stim[:cs, :cs]); ax.plot(0, 0, "+", color="#d62728", ms=12, mew=2.2, clip_on=False)
        f.text(1.05, HEAD, "Stimulus", weight="bold", fontsize=14); f.arrow(1.95, 2.75, MID, "VGG-16")
        for c, q in zip(pick, ys):
            m = feat[c, :cf, :cf]; f.panel(2.95, q - .29, .58, .58, m, cmap="Greys", vmin=m.min(), vmax=np.percentile(m, 99.7)); weights(f, c, q, pick.index(c))
        f.dots(3.24, .86)
    def finish(f, m, x=13.5):
        f.arrow(12.95, 13.4, MID)
        for q, z, t in ((x, avg + R[m]["add"], "Predicted map"), (x + 1.75, y, "Measured map")):
            f.panel(q, MID - 1.65 * asp / 2, 1.65, 1.65 * asp, cortex(z), **hot); f.text(q + .825, HEAD, t, weight="bold", fontsize=14)
        f.text(x + .825, MID - 1.65 * asp / 2 - .22, f"r = {r[m]:.2f}", fontsize=14)
    def plus_average(f, x, z, label):
        f.panel(x, MID + .12, 1.75, 1.75 * asp, cortex(z), **div); f.text(x + .875, MID + .28 + 1.75 * asp, label, fontsize=11, color=GREY); f.text(x + .875, MID - .06, "+", fontsize=16)
        f.panel(x, MID - .25 - 1.75 * asp, 1.75, 1.75 * asp, cortex(avg), **hot); f.text(x + .875, MID - .43 - 1.75 * asp, "Average map", fontsize=11, color=GREY)

    # 1 average map
    f = Row("Average map", "Ignores the image: the mean of all training maps")
    key = tr.stimulus_id + "@" + tr.date.astype(str).where(tr.stimulus_id.str.startswith("letter"), "")
    ex = ["bar_vertical_1@", "triangle_contour_0.8@", "circle_contour_0.6@", "filled_circle_0.6@", "letter_A_1@201118a", "letter_N_1@201118c"]
    for i, k in enumerate(ex):
        q = Y[(key == k).to_numpy()].mean(0); f.panel(.4 + 1.95 * (i % 3), MID + .15 - (i // 3) * (1.75 * asp + .3), 1.75, 1.75 * asp, cortex(q), **hot)
    f.text(3.2, HEAD, "Measured maps of the training stimuli", weight="bold", fontsize=14); f.text(3.2, .35, f"{len(tr):,} trials of shapes and letters; the tested ones are left out", fontsize=11, color=GREY)
    f.arrow(6.5, 7.6, MID, "Mean"); f.panel(7.8, MID - 1.05 * asp, 2.1, 2.1 * asp, cortex(avg), **hot); f.text(8.85, HEAD, "Average map", weight="bold", fontsize=14)
    f.arrow(10.05, 13.4, MID, "The same prediction for every stimulus"); finish(f, "average map"); f.save("model_chain__1_average_map")

    # 2 full linear map
    f = Row("Linear", "No retinotopic map: every pixel learns a weight for every channel at every image position")
    vw = np.percentile(np.abs(wf[pick][:, 2:cf, 2:cf]), 99.5)
    def wmap(f, c, q, i): f.text(3.79, q, "×", fontsize=14); f.panel(4.05, q - .29, .58, .58, wf[c, :cf, :cf], cmap="PuOr_r", vmin=-vw, vmax=vw)
    start(f, wmap); f.dots(4.34, .86); f.text(3.8, HEAD, "128 activation maps × weight maps", weight="bold", fontsize=14); f.text(3.8, 3.83, "Weight maps of one pixel (marked)", fontsize=11, color=GREY)
    f.arrow(5.0, 6.3, MID, "Sum all"); one_px = np.full(len(y), np.nan); one_px[v] = 1
    ax = f.panel(6.5, MID - 1.05 * asp, 2.1, 2.1 * asp, np.where(np.isfinite(cortex(y)), .9, np.nan), cmap="Greys", vmin=0, vmax=3)
    rb, cb = rr[v] - box[0].start, cc[v] - box[1].start; ax.plot(cb, rb, "s", color="#6a3d9a", ms=8, mec="white", mew=1.2)
    f.text(7.55, HEAD, "Value of one pixel", weight="bold", fontsize=14); f.arrow(8.75, 10.95, MID, "Repeat for every pixel"); f.text(9.85, MID - .25, "New weights each time", fontsize=11, color=GREY)
    plus_average(f, 11.1, R["full linear map"]["add"], "What the model adds"); finish(f, "full linear map"); f.save("model_chain__2_full_linear_map")

    # 3 C+1
    f = Row("Retinotopic", "Schira map: every pixel looks at its own place in the image, with the same 128 weights")
    size = np.argsort(np.argsort(np.abs(w * energy))) / 127
    def wsq(f, c, q, i):
        f.text(3.79, q, "×", fontsize=14); f.f.add_artist(Rectangle((3.98 / W, (q - .17) / f.h), .34 / W, .34 / f.h, transform=f.f.transFigure, fc=plt.get_cmap("PuOr_r")(.5 + .45 * np.sign(w[c]) * (.3 + .7 * size[c])), ec=GREY, lw=.6))
        f.text(4.57, q, f"$w_{{{i + 1 if i < 4 else 128}}}$", fontsize=13)
    start(f, wsq); f.dots(4.15, .86); f.text(3.8, HEAD, "128 activation maps × weights", weight="bold", fontsize=14); f.text(3.8, 3.83, "One weight per map, the same for all pixels", fontsize=11, color=GREY)
    f.arrow(5.0, 5.7, MID, "Sum"); d = drive - np.median(drive); vd = np.percentile(np.abs(d[2:cf, 2:cf]), 99.5)
    f.panel(5.85, MID - .8, 1.6, 1.6, d[:cf, :cf], cmap="PuOr_r", vmin=-vd, vmax=vd); f.text(6.65, HEAD, "Weighted sum", weight="bold", fontsize=14); f.text(6.65, 3.83, "Still in the image", fontsize=11, color=GREY); f.arrow(7.55, 8.0, MID)
    def schira_stim():
        ok = lut.valid
        # the stimulus itself, read at each cortical point's place in the image (10 points per pixel)
        n0, n1 = box[0].stop - box[0].start, box[1].stop - box[1].start
        g = np.meshgrid(box[0].start - .5 + (np.arange(n0 * 10) + .5) / 10, box[1].start - .5 + (np.arange(n1 * 10) + .5) / 10, indexing="ij")
        at = [map_coordinates(np.where(ok, q, np.nan), g, order=1, mode="nearest") * stim.shape[0] / lut.canvas_size for q in (lut.stim_row, lut.stim_col)]
        seen = np.isfinite(at[0]) & np.isfinite(at[1]); gray = stim[..., 0].astype(float); v = np.zeros(seen.shape)
        v[seen] = map_coordinates(np.abs(gray - np.median(gray)), [q[seen] for q in at], order=1, mode="nearest")
        return v > v.max() * .4
    def schira(f, x, y0, wd, ht):
        ax = f.f.add_axes([x / W, (y0 + f.dy) / f.h, wd / W, ht / f.h]); ax.axis("off"); ax.set_aspect("equal"); ok = lut.valid
        n0, n1 = box[0].stop - box[0].start, box[1].stop - box[1].start
        ax.imshow(np.where(schira_stim(), 1.0, np.nan), cmap="Greys", vmin=0, vmax=1, extent=(-.5, n1 - .5, n0 - .5, -.5), interpolation="nearest", zorder=3)
        ax.contour(np.where(ok, np.hypot(lut.x_deg, lut.y_deg), np.nan)[box], levels=[.5, .75, 1, 1.5, 2, 2.5], colors=TEAL, linewidths=1.2)
        ax.contour(np.where(ok, np.degrees(np.arctan2(lut.y_deg, lut.x_deg)), np.nan)[box], levels=np.arange(-90, 1, 15), colors=GREY, linewidths=.8); ax.set_xlim(-.5, n1 - .5); ax.set_ylim(n0 - .5, -.5)
    schira(f, 8.05, MID - .8, 2.4, 1.6); f.text(9.25, HEAD, "Schira map", weight="bold", fontsize=14); f.text(9.25, 3.83, "Where the stimulus falls on V1", fontsize=11, color=GREY); f.arrow(10.55, 11.0, MID)
    plus_average(f, 11.1, R["C+1"]["add"], "What the model adds"); finish(f, "C+1"); f.save("model_chain__3_C_plus_1")

    # 4 combined
    f = Row("Retinotopic + linear", "The retinotopic model first, then a linear model trained on the residuals: what it misses", dy=2.35)
    start(f, lambda *_: None); f.text(3.24, HEAD, "128 activation maps", weight="bold", fontsize=14)
    base, rest = R["combined"]["base"], R["combined"]["add"] - R["combined"]["base"]; top, low = MID + .2, MID - .35 - 1.75 * asp
    f.arrow(3.75, 5.0, MID + .1, y1=top + .87 * asp); f.arrow(3.75, 5.0, MID - .1, y1=low + .87 * asp)
    f.text(5.95, top + .87 * asp + .13, "Retinotopic", weight="bold", fontsize=15); f.text(5.95, top + .87 * asp - .15, "Shared weights + Schira map", fontsize=11, color=GREY)
    f.text(5.95, low + .87 * asp + .13, "Linear", weight="bold", fontsize=15); f.text(5.95, low + .87 * asp - .15, "Trained on the residuals", fontsize=11, color=GREY)
    f.arrow(7.0, 7.45, top + .87 * asp); f.arrow(7.0, 7.45, low + .87 * asp)
    f.panel(7.55, top, 1.75, 1.75 * asp, cortex(base), **div); f.panel(7.55, low, 1.75, 1.75 * asp, cortex(rest), **div); f.text(8.42, MID - .07, "+", fontsize=16); f.text(8.42, HEAD, "Two parts", weight="bold", fontsize=14)
    f.arrow(9.45, 10.95, MID, "Sum"); plus_average(f, 11.1, R["combined"]["add"], "What the model adds"); finish(f, "combined")
    assert np.abs(base - R["C+1"]["add"]).max() < 1e-3 * base.std()        # the first part is the C+1 model itself
    # new location: the same letter at another location, which is in training; new shape: the stimulus itself is left out, so another letter
    other = "201118a" if a.session != "201118a" else "201118d"
    ek = f"{a.stim}@{other}" if place else "letter_A_1@201118a" if a.stim != "letter_A_1" else "letter_D_1@201118a"
    en = f"letter {ek.split('_')[1]}" + (" at another location" if place else "")
    e = (key == ek).to_numpy(); assert e.any(), f"{ek} is not in training"; print("residual example:", ek, int(e.sum()), "training trials")
    ef = m35.flat_features(tr[e].iloc[:1].reset_index(drop=True), **FK)[0].reshape(128, 56, 56)
    ey, ep = Y[e].mean(0), warp_feature_map(np.tensordot(w, ef, 1)[None].astype(float), lut)[0][v1] + b
    y0 = -1.95; ph = 1.75 * asp; c0 = y0 + ph / 2
    f.f.add_artist(Rectangle((.15 / W, .08 / f.h), 12.9 / W, 2.2 / f.h, transform=f.f.transFigure, fc="#f4f4f4", ec="none", zorder=-1))
    f.text(.4, c0 + .32, "Training the second part", ha="left", weight="bold", fontsize=14); f.text(.4, c0, f"Example: {en}, in training", ha="left", fontsize=11, color=GREY)
    f.text(.4, c0 - .3, "Same for every training trial", ha="left", fontsize=11, color=GREY)
    eh = dict(cmap="mapgeog", vmin=np.percentile(ey, 2), vmax=np.percentile(ey, 99.5)); vr = np.percentile(np.abs(ey - ep), 99.5)
    for x, q, l, k in ((3.75, ey, "Measured", eh), (6.05, ep, "Retinotopic prediction", eh), (8.35, ey - ep, "Residual", dict(cmap="PuOr_r", vmin=-vr, vmax=vr))):
        f.panel(x, y0, 1.75, ph, cortex(q), **k); f.text(x + .875, y0 + ph + .16, l, fontsize=12, color=INK)
    f.text(5.77, c0, "−", fontsize=20); f.text(8.07, c0, "=", fontsize=20); f.arrow(10.25, 11.0, c0, "Learn"); f.text(11.95, c0 + .13, "Linear", weight="bold", fontsize=14); f.text(11.95, c0 - .15, "Second part", fontsize=11, color=GREY)
    f.save("model_chain__4_combined")
    n0, n1 = box[0].stop - box[0].start, box[1].stop - box[1].start; ok = lut.valid
    np.savez_compressed(OUT / "results/model_chain_data.npz", stim=stim[:cs, :cs], feat=feat[pick][:, :cf, :cf], w=w[pick], size=size[pick], wf=wf[pick][:, :cf, :cf], vw=vw, drive=d[:cf, :cf], vd=vd,
             seen=schira_stim(), ecc=np.where(ok, np.hypot(lut.x_deg, lut.y_deg), np.nan)[box], ang=np.where(ok, np.degrees(np.arctan2(lut.y_deg, lut.x_deg)), np.nan)[box],
             measured=cortex(y), avg=cortex(avg), lo=lo, hi=hi, ve=ve, pixel=[rb, cb], base=cortex(base), rest=cortex(rest), train=np.stack([cortex(Y[(key == k).to_numpy()].mean(0)) for k in ex]),
             ey=cortex(ey), ep=cortex(ep), efeat=ef[pick][:, :cf, :cf], n_train=len(tr), **{"pred_" + m.replace(" ", "_").replace("+", ""): cortex(avg + R[m]["add"]) for m in R}, **{"r_" + m.replace(" ", "_").replace("+", ""): r[m] for m in R})
    ims = [Image.open(OUT / "figures" / f"model_chain__{n}.png").convert("RGB") for n in ("1_average_map", "2_full_linear_map", "3_C_plus_1", "4_combined")]
    big = Image.new("RGB", (ims[0].width, sum(i.height for i in ims)), "white"); yy = 0
    for i in ims: big.paste(i, (0, yy)); yy += i.height
    big.save(OUT / "figures/model_chain__all.png"); print("example:", uid)


if __name__ == "__main__":
    main()
