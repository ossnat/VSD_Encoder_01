#!/usr/bin/env python3
"""Corner / line-end and edge enhancement in the measured VSD maps, against the encoding models' predictions.

Question: do the measured maps respond more at corners and bar ends (or at the edges of filled shapes) than the
models predict, once eccentricity is taken into account?

Every fit pixel is placed in the visual field through the Schira LUT (``stim_row``, ``stim_col``: canvas pixels,
35 px/deg, fixation at the canvas corner). Per held-out stimulus:

* Contour stimuli (bars, triangle, circle contours): the pixels whose visual-field point lies on the drawn line
  ("on-ink", same half-camera-pixel rule as the footprint, no widening). Each gets its eccentricity and its distance
  to the nearest corner / line end (bars: the two ends; triangle: the three vertices; circles: none, the control).
* Filled discs: the signed distance of each pixel's visual-field point to the disc edge (negative inside).

Values are stimulus-specific: the measured mean map minus the shared intercept M (training mean map), and each
model's prediction minus the same M (= its centred prediction); the residual is measured - predicted.

Corner test: on all on-ink pixels of the contour stimuli, ordinary least squares
``value ~ stimulus (one constant each) + log(eccentricity) + near_corner`` with near_corner = within
``--corner-deg`` of a corner or line end. The near_corner coefficient is reported for the measured maps, each model
and the residuals, with a 95% interval from resampling the test trials of each stimulus (measured only; the
predictions are fixed). The circle contours have no corners and anchor the eccentricity slope.

Writes ``corner_test.csv``, ``pixels.csv`` and ``edge_corner_profiles.png`` into ``--out``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import ConvexHull

from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.model_comparison import fair_predictions
from src.paths import project_root, resolve_data_path
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config
from src.schira_encoding.io import resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.schema import lut_path
from src.stimuli.identity import attach_stimulus_ids

RUNS = {"shared weights": "global", "full linear map": "flattened"}   # readouts of --run-set
CONTOUR = {"black_bar_vertical_1": "bar", "black_bar_horizontal_1": "bar", "black_triangle_contour_0.8": "triangle",
           "black_circle_contour_0.3": "circle", "black_circle_contour_0.6": "circle",
           "white_circle_contour_0.3": "circle"}
FILLED = ["white_filled_circle_0.8", "white_filled_circle_0.3", "black_filled_circle_0.3"]
STIM = list(CONTOUR) + FILLED


def ink_of(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    vals, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
    return np.abs(rgb - vals[counts.argmax()]).max(axis=2) > 1


def corners_of(ink: np.ndarray, kind: str) -> np.ndarray:
    """Corner / line-end points (row, col; pixel centres) of a contour stimulus."""
    pts = np.argwhere(ink).astype(float) + 0.5
    if kind == "circle":
        return np.zeros((0, 2))
    if kind == "bar":
        axis = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        proj = (pts - pts.mean(0)) @ axis
        return np.array([pts[proj.argmin()], pts[proj.argmax()]])
    hull = pts[ConvexHull(pts).vertices]                                   # triangle: 3 hull points of max area
    best, tri = -1.0, None
    n = len(hull)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = hull[i], hull[j], hull[k]
                area = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
                if area > best:
                    best, tri = area, np.array([a, b, c])
    return tri


def sample(img: np.ndarray, lut: SchiraLUT) -> np.ndarray:
    return map_coordinates(img, [lut.stim_row.ravel(), lut.stim_col.ravel()], order=1, mode="constant",
                           cval=np.nan).reshape(lut.valid.shape)


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_set_arg(ap)
    ap.add_argument("--config", type=Path, default=None, help="default: the config of --run-set")
    ap.add_argument("--corner-deg", type=float, default=0.1, help="near-corner radius in degrees")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--values", choices=("raw", "specific"), default="raw",
                    help="raw: measured mean map and full (fair) predictions; specific: both minus the training mean "
                         "map M. M is a blob centred where most shapes appear, so 'specific' can by itself raise "
                         "bar ends and disc rims; residuals are the same either way")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.config = args.config or set_config(repo, args.run_set)
    args.out = (args.out or out_dir(repo, args.run_set, "edge_corner")) / args.values
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.config.read_text())
    win = yaml.safe_load((repo / cfg["window_config"]).read_text())
    stim_cfg = yaml.safe_load((repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).read_text())
    ppd, canvas = float(stim_cfg["pixels_per_deg"]), int(stim_cfg["canvas_size"])
    spatial = tuple(int(v) for v in cfg["spatial_size"])
    lut = SchiraLUT.load(lut_path(resolve_output_root(cfg["paths"]["schira_encoding_root"], repo), str(cfg["monkey"]),
                                  schira_set=str(cfg["schira_set"]), anchor_session=str(cfg["anchor_session"]),
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    pairs = pd.read_parquet(encoding_pairs_manifest_path(
        resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), str(cfg["monkey"]), str(win["window_id"])))
    pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists].copy())

    px = np.load(run_dir(repo, args.run_set, RUNS["shared weights"]) / "fit_pixels.npy")
    y, stim, m_trial, preds, _, _ = fair_predictions({k: run_dir(repo, args.run_set, v) for k, v in RUNS.items()},
                                                    run_dir(repo, args.run_set, "mean_map"), STIM)
    ecc = np.hypot(lut.x_deg, lut.y_deg)[px]
    dr_i, dr_j = np.gradient(lut.stim_row)
    dc_i, dc_j = np.gradient(lut.stim_col)
    half_px = (0.5 * np.maximum(np.hypot(dr_i, dc_i), np.hypot(dr_j, dc_j)) + 0.5)[px]
    srow, scol = lut.stim_row[px], lut.stim_col[px]

    rows, trials = [], {}
    for s in STIM:
        paths = pairs.loc[pairs.stimulus_id.astype(str) == s, "image_path"].unique()
        inks = [ink_of(resolve_data_path(p, repo)) for p in paths]
        if any(not np.array_equal(inks[0], k) for k in inks[1:]):
            raise SystemExit(f"{s}: its stimulus images differ")
        ink = inks[0]
        sel = stim == s
        off = m_trial[sel] if args.values == "specific" else 1.0        # raw: F/F0 - 1 = ΔF/F
        ys = y[sel] - off                                                   # test trials (raw or minus M)
        trials[s] = ys
        vals = {"measured": ys.mean(0)} | {k: (v[0][sel] - off).mean(0) for k, v in preds.items()}
        if s in CONTOUR:
            d_ink = sample(distance_transform_edt(~ink), lut)[px]
            on = np.nan_to_num(d_ink, nan=1e9) <= half_px
            cps = corners_of(ink, CONTOUR[s])
            d_corner = (np.sqrt(((np.stack([srow, scol], 1)[:, None] - cps[None]) ** 2).sum(-1)).min(1) / ppd
                        if len(cps) else np.full(len(srow), np.inf))
            # bars: position along the bar, 0 = the end nearest fixation
            if CONTOUR[s] == "bar":
                near = cps[np.argmin(np.hypot(*cps.T))]
                far = cps[np.argmax(np.hypot(*cps.T))]
                u = (far - near) / np.linalg.norm(far - near)
                along = ((np.stack([srow, scol], 1) - near) @ u) / ppd
            else:
                along = np.full(len(srow), np.nan)
            for i in np.nonzero(on)[0]:
                rows.append(dict(stimulus=s, kind=CONTOUR[s], pixel=i, ecc=ecc[i], d_corner=d_corner[i],
                                 along=along[i], signed_edge=np.nan, **{k: v[i] for k, v in vals.items()}))
        else:
            sd = (distance_transform_edt(~ink) - distance_transform_edt(ink))   # signed, negative inside (px)
            sdl = sample(sd, lut)[px] / ppd
            keep = np.isfinite(sdl) & (sdl < 0.3)
            for i in np.nonzero(keep)[0]:
                rows.append(dict(stimulus=s, kind="filled", pixel=i, ecc=ecc[i], d_corner=np.nan, along=np.nan,
                                 signed_edge=sdl[i], **{k: v[i] for k, v in vals.items()}))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pixels.csv", index=False)

    # ---------------- corner test: value ~ stimulus + log ecc + near_corner (contour stimuli, on-ink pixels)
    c = df[df.kind != "filled"].reset_index(drop=True)
    c["near_corner"] = (c.d_corner <= args.corner_deg).astype(float)
    stims = list(dict.fromkeys(c.stimulus))
    X = np.column_stack([(c.stimulus == s).to_numpy(float) for s in stims] + [np.log(c.ecc), c.near_corner])
    P = np.linalg.pinv(X)                                                    # coefficients = P @ values
    labels = ["measured", *RUNS]
    coef = {k: P @ c[k].to_numpy() for k in labels}
    coef |= {f"residual vs {k}": P @ (c["measured"] - c[k]).to_numpy() for k in RUNS}
    # bootstrap over test trials (each stimulus resampled on its own)
    rng = np.random.default_rng(0)
    idx = {s: c.index[c.stimulus == s].to_numpy() for s in stims}
    pix = {s: c.loc[idx[s], "pixel"].to_numpy() for s in stims}
    boot = {k: [] for k in ["measured", *[f"residual vs {k}" for k in RUNS]]}
    for _ in range(args.n_boot):
        m = np.empty(len(c))
        for s in stims:
            t = trials[s]
            m[idx[s]] = t[rng.integers(0, len(t), len(t))][:, pix[s]].mean(0)
        boot["measured"].append(P @ m)
        for k in RUNS:
            boot[f"residual vs {k}"].append(P @ (m - c[k].to_numpy()))
    out = []
    for k, b in coef.items():
        row = {"values": k, "near_corner (x1e4)": 1e4 * b[-1], "log_ecc (x1e4)": 1e4 * b[-2]}
        if k in boot:
            bb = np.array(boot[k])
            for j, name in ((-1, "near_corner"), (-2, "log_ecc")):
                lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
                row[f"{name} 95% CI (x1e4)"] = f"[{1e4 * lo:.2f}, {1e4 * hi:.2f}]"
        out.append(row)
    res = pd.DataFrame(out).set_index("values")
    res.attrs["n"] = len(c)
    res.to_csv(args.out / "corner_test.csv")
    n_near = int(c.near_corner.sum())
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"on-ink pixels: {len(c)} ({n_near} near a corner/end, radius {args.corner_deg} deg)")
        print(res)
        print(c.groupby("stimulus").agg(n=("pixel", "size"), near=("near_corner", "sum"),
                                        ecc_min=("ecc", "min"), ecc_max=("ecc", "max")))

    # ---------------- figure
    colors = {"measured": "k", "shared weights": "#1f7a8c", "full linear map": "#c8601e"}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))

    def binned(ax, x, d, key, bins, **kw):
        cnt, _ = np.histogram(x, bins)
        mean = np.histogram(x, bins, weights=d[key])[0] / np.maximum(cnt, 1)
        ctr = 0.5 * (bins[1:] + bins[:-1])
        ok = cnt >= 3
        ax.plot(ctr[ok], 1e4 * mean[ok], "-o", ms=3.5, color=colors.get(key, "grey"), label=key, **kw)

    for ax, s in zip(axs[0], ["black_bar_vertical_1", "black_bar_horizontal_1", "black_triangle_contour_0.8"]):
        d = c[c.stimulus == s]
        if CONTOUR[s] == "bar":
            x, xl = d.along.to_numpy(), "position along the bar (deg; 0 = end nearest fixation)"
            bins = np.linspace(-0.1, 1.1, 13)
        else:
            x, xl = d.d_corner.to_numpy(), "distance to the nearest vertex (deg)"
            bins = np.linspace(0, 0.45, 10)
        ax.scatter(x, 1e4 * d.measured, s=6, color="0.75", zorder=1)
        for k in labels:
            binned(ax, x, d, k, bins)
        ax2 = ax.twinx()
        ax2.plot(x, d.ecc, ".", ms=2, color="#7a5195", alpha=0.4)
        ax2.set_ylabel("eccentricity (deg)", color="#7a5195", fontsize=9)
        ax.set_title(s.replace("_", " "), fontsize=11)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel("response (ΔF/F ×1e4)", fontsize=9)
        ax.axhline(0, color="0.6", lw=0.8)
    axs[0, 0].legend(fontsize=8, loc="upper right")

    ax = axs[1, 0]
    for s in [k for k, v in CONTOUR.items() if v == "circle"]:
        d = c[c.stimulus == s]
        o = np.argsort(d.ecc.to_numpy())
        ax.plot(d.ecc.to_numpy()[o], 1e4 * d.measured.to_numpy()[o], ".", ms=4, label=s.replace("_", " "))
    ax.set_title("control: circle contours (no corners)", fontsize=11)
    ax.set_xlabel("eccentricity (deg)", fontsize=9)
    ax.set_ylabel("measured (ΔF/F ×1e4)", fontsize=9)
    ax.legend(fontsize=8)

    f = df[df.kind == "filled"]
    bins = np.linspace(-0.45, 0.3, 16)
    for ax, keys, title in ((axs[1, 1], ["measured"], "filled discs: measured"),
                            (axs[1, 2], ["measured", *RUNS], "white filled disc 0.8: measured vs models")):
        for s in (FILLED if len(keys) == 1 else ["white_filled_circle_0.8"]):
            d = f[f.stimulus == s]
            for k in keys:
                cnt, _ = np.histogram(d.signed_edge, bins)
                mean = np.histogram(d.signed_edge, bins, weights=d[k])[0] / np.maximum(cnt, 1)
                ctr = 0.5 * (bins[1:] + bins[:-1])
                ok = cnt >= 3
                lab = s.replace("_", " ") if len(keys) == 1 else k
                ax.plot(ctr[ok], 1e4 * mean[ok], "-o", ms=3.5, label=lab,
                        color=None if len(keys) == 1 else colors[k])
        ax.axvline(0, color="0.4", ls="--", lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel("signed distance to the disc edge (deg; negative = inside)", fontsize=9)
        ax.set_ylabel("response (ΔF/F ×1e4)", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
    b = res.loc["measured"]
    r1 = res.loc["residual vs shared weights"]
    vdesc = ("stimulus-specific = mean map minus training mean map" if args.values == "specific"
             else "raw mean maps and full predictions, intercept included")
    fig.suptitle(f"Corner / line-end and edge profiles (frames 35–45; {vdesc})\n"
                 f"near-corner effect (on-ink pixels, eccentricity regressed out): measured "
                 f"{b['near_corner (x1e4)']:.2f} {b['near_corner 95% CI (x1e4)']}, residual vs shared weights "
                 f"{r1['near_corner (x1e4)']:.2f} {r1['near_corner 95% CI (x1e4)']} (×1e4 ΔF/F)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out / "edge_corner_profiles.png", dpi=200, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
