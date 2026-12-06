"""One report per global-channel-ridge run: predictions on the brain image, metrics and their spatial maps.

A run is a leave-one-out folder (``leave_stimulus_out`` / ``leave_location_out``, one model per fold in
``folds/<fold_id>.joblib``) or a leave-all-letters-out folder (one model, ``global_channel_ridge.joblib``).
All held-out test trials are predicted with their own fold's model and pooled, then:

* trial spatial r      Pearson r over pixels, per test trial (``r_mean_test_masked`` of the old summaries)
* mean-map spatial r   Pearson r over pixels between the trial-mean measured and predicted map of each stimulus
* pixel r (trials)     per pixel, r across all pooled test trials
* pixel r (stimuli)    per pixel, r across the stimulus means (the "final per-pixel r")
* noise ceiling        per pixel, r across stimuli between odd-trial and even-trial means of the measured data

All r's use the fit mask (Schira LUT area within the noise-ceiling hull). Files written into the run folder:
``orig_vs_pred.png``, ``metrics.png``, ``summary.json``, ``per_stimulus.csv``, ``maps.npz``,
``channel_weights.csv`` (every channel's weight; mean/min/max over folds) and ``top_channels.png`` (the channels
with the largest |weight| and what each one adds to the prediction of each stimulus: weight x standardized channel).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import replace
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

from src.DL_features.schema import stimulus_map_path
from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.loss_roi import parse_loss_roi_arg, resolve_loss_roi
from src.evaluation.mask import masked_map_summary, masked_pearson_r
from src.evaluation.pixel_correlation import pixel_correlation_across_trials
from src.paths import resolve_data_path
from src.plotting_colormaps import VSD_CMAP, register_mapgeog
from src.schira_encoding.global_channel_model import predict_global_channel_ridge
from src.schira_encoding.io import build_schira_xy, resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.schema import lut_path
from src.stimuli.identity import attach_stimulus_ids

TITLES = {
    "stimulus": "Leave-stimulus-out: no trial of the held-out stimulus in training",
    "location": "Leave-location-out: the held-out letter is in training only at its other positions",
    "letters": "Leave-all-letters-out: no letter in training",
}
METRICS = [  # (summary key, label)
    ("trial_r_mean", "trial spatial r"),
    ("mean_map_r_mean", "mean-map spatial r"),
    ("pixel_r_trials_mean", "pixel r (trials)"),
    ("pixel_r_stimuli_mean", "pixel r (stimuli)"),
    ("noise_ceiling_mean", "noise ceiling"),
]


def _yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text()) or {}


# ---------------------------------------------------------------- stimulus footprint on the camera grid

def stimulus_footprint(image_paths, lut: SchiraLUT, repo: Path, spread_px: int) -> np.ndarray:
    """Camera pixels onto which the stimulus ink maps (Schira LUT), widened by ``spread_px`` camera pixels.

    A camera pixel counts as ink when the nearest ink pixel of the stimulus image is within half a camera
    pixel (in stimulus pixels), so points and thin lines are never lost between camera pixels.
    """
    dr_i, dr_j = np.gradient(lut.stim_row)
    dc_i, dc_j = np.gradient(lut.stim_col)
    half_px = 0.5 * np.maximum(np.hypot(dr_i, dc_i), np.hypot(dr_j, dc_j)) + 0.5
    core = np.zeros(lut.valid.shape, bool)
    for p in sorted(set(map(str, image_paths))):
        rgb = np.asarray(Image.open(resolve_data_path(p, repo)).convert("RGB"), dtype=np.int16)
        vals, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
        ink = np.abs(rgb - vals[counts.argmax()]).max(axis=2) > 1              # background = the most common colour
        dist = distance_transform_edt(~ink)
        d = map_coordinates(dist, [lut.stim_row.ravel(), lut.stim_col.ravel()], order=1, mode="constant",
                            cval=1e9).reshape(lut.valid.shape)
        core |= lut.valid & np.nan_to_num(d <= half_px)
    if spread_px > 0:
        yy, xx = np.mgrid[-spread_px:spread_px + 1, -spread_px:spread_px + 1]
        core = binary_dilation(core, structure=(yy ** 2 + xx ** 2) <= spread_px ** 2)
    return core


def brain_background(repo: Path, anchor: str, fallback: np.ndarray) -> np.ndarray:
    """Mean vessel image of the anchor session (session-register cache), else ``fallback``; scaled to 0–1."""
    p = repo / "experiments/session_register/runs/cache" / f"mean_vessel__{anchor}.npy"
    img = gaussian_filter(np.nan_to_num(np.load(p) if p.is_file() else fallback, nan=np.nanmean(fallback)), 0.8)
    lo, hi = np.nanpercentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)


# ---------------------------------------------------------------- run loading

def _load_run(run: Path, cfg: dict, repo: Path, window_id: str):
    """[(stimulus_id, model, test pairs, extra label)], protocol."""
    prm = _yaml(run / "params.yaml")
    if (run / "global_channel_ridge.joblib").is_file():                     # leave-all-letters-out
        session = str(prm["test_session"])
        pairs = pd.read_parquet(encoding_pairs_manifest_path(
            resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), str(cfg["monkey"]), window_id))
        pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists])
        pairs = pairs[pairs.stimulus_id.str.startswith("letter_") & (pairs.date.astype(str) == session)]
        model = joblib.load(run / "global_channel_ridge.joblib")
        return [(sid, model, g, "") for sid, g in pairs.groupby("stimulus_id")], "letters", prm
    protocol = {"B": "stimulus"}.get(str(prm.get("protocol")), str(prm.get("protocol")))
    items = []
    files = sorted((run / "folds").glob("*.joblib"))
    index = run / "folds_index.yaml"
    if index.exists():                       # only this run's folds; a stale file from an earlier run is skipped
        keep = {str(e["fold_id"]) for e in (yaml.safe_load(index.read_text()) or {}).get("folds", [])}
        files = [f for f in files if f.stem in keep]
    for f in files:
        d = joblib.load(f)
        te = d["pairs"][d["pairs"].loo_split == "test"]
        where = f"({te.pos_x_deg.iloc[0]:g}°, {te.pos_y_deg.iloc[0]:g}°)" if protocol == "location" else ""
        items.append((str(te.stimulus_id.iloc[0]), d["model"], te, where))
    if not items:
        raise SystemExit(f"no folds/*.joblib in {run}")
    return items, protocol, prm


# ---------------------------------------------------------------- report

def make_run_report(run: Path, config: Path, repo: Path, spread_px: int = 6, n_top: int = 10,
                    n_channel_stimuli: int = 5) -> dict:
    run = Path(run)
    cfg = _yaml(config)
    win = _yaml(repo / cfg.get("window_config", "configs/windows/evoked_35_46.yaml"))
    window_id = str(win["window_id"])
    items, protocol, prm = _load_run(run, cfg, repo, window_id)
    schira_set, anchor = str(prm["schira_set"]), str(prm["anchor_session"])
    slug, layer = str(prm["model_slug"]), str(prm["feature_layer"])
    monkey, spatial = str(cfg["monkey"]), tuple(int(x) for x in cfg["spatial_size"])
    canvas = int(_yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).get("canvas_size", 210))
    out_root = resolve_output_root(cfg["paths"]["schira_encoding_root"], repo)
    lut = SchiraLUT.load(lut_path(out_root, monkey, schira_set=schira_set, anchor_session=anchor,
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    roi_mode, roi_path = parse_loss_roi_arg(str(prm.get("loss_roi", "noise_ceiling_hull")))   # the run's own mask
    hull, _ = resolve_loss_roi(mode=roi_mode, mask_path=roi_path, repo=repo, spatial_size=spatial, disk_radius=50)
    xy_kw = dict(repo=repo, out_root=out_root, monkey=monkey, model_slug=slug, feature_layer=layer,
                 schira_set=schira_set, anchor_session=anchor, spatial_size=spatial,
                 register_root=resolve_output_root(cfg["paths"]["session_register_root"], repo))
    fit = items[0][1].valid                                                  # LUT area within the hull
    weights = np.stack([np.asarray(m.weights, np.float64) for _, m, _, _ in items])    # (models, C); 1 row per fold
    top = np.argsort(-np.abs(weights.mean(0)))[:n_top]
    show_k = set(np.linspace(0, len(items) - 1, min(n_channel_stimuli, len(items))).round().astype(int).tolist())
    features_root = resolve_data_path(cfg["paths"]["dl_features_stimuli_root"], repo)
    in_image = {}                                     # stimulus index -> (grey image 224x224, raw top-channel maps)

    rows, names, obs_m, pred_m, odd_m, even_m, feet, ys, yhs, contrib = [], [], [], [], [], [], [], [], [], []
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)   # pixels outside the chamber are NaN
    for sid, model, te, where in items:
        x, y = build_schira_xy(te, **xy_kw)
        yh = predict_global_channel_ridge(x, replace(model, valid=lut.valid.copy()))
        tr = [masked_pearson_r(y[i], yh[i], fit) for i in range(len(y))]
        om, pm = np.nanmean(y, 0), np.nanmean(yh, 0)
        names.append(f"{sid} {where}".strip())
        obs_m.append(om); pred_m.append(pm)
        odd_m.append(np.nanmean(y[1::2], 0)); even_m.append(np.nanmean(y[0::2], 0))
        feet.append(stimulus_footprint(te.image_path, lut, repo, spread_px))
        ys.append(y[:, fit]); yhs.append(yh[:, fit])
        contrib.append(channel_contributions(x[:, top], model, top))
        if len(contrib) - 1 in show_k:
            r0 = te.iloc[0]
            raw = np.load(stimulus_map_path(features_root, monkey, slug, layer, str(r0.date), str(r0.condition)),
                          mmap_mode="r")
            img = Image.open(resolve_data_path(str(r0.image_path), repo)).convert("L").resize((224, 224))
            in_image[len(contrib) - 1] = (np.asarray(img, np.float32), np.asarray(raw[top], np.float32))
        rows.append(dict(stimulus=names[-1], n_trials=len(te), n_sessions=int(te.date.nunique()),
                         trial_r=float(np.nanmean(tr)), mean_map_r=masked_pearson_r(om, pm, fit)))
    obs_m, pred_m, feet = np.stack(obs_m), np.stack(pred_m), np.stack(feet)

    def on_fit(v):                                                           # pixel vector -> map
        m = np.full(spatial, np.nan, np.float32); m[fit] = v; return m
    y_all, yh_all = np.concatenate(ys)[:, :, None], np.concatenate(yhs)[:, :, None]
    maps = dict(
        pixel_r_trials=on_fit(pixel_correlation_across_trials(y_all, yh_all)[:, 0]),
        pixel_r_stimuli=on_fit(pixel_correlation_across_trials(obs_m[:, fit, None], pred_m[:, fit, None])[:, 0]),
        noise_ceiling=on_fit(pixel_correlation_across_trials(np.stack(odd_m)[:, fit, None],
                                                             np.stack(even_m)[:, fit, None])[:, 0]),
    )
    per = pd.DataFrame(rows)
    summary = dict(
        run=str(run.relative_to(out_root)) if run.is_relative_to(out_root) else str(run),
        protocol=protocol, model_slug=slug, feature_layer=layer, schira_set=schira_set, anchor_session=anchor,
        window_id=window_id, n_stimuli=len(rows), n_test_trials=int(per.n_trials.sum()),
        trial_r_mean=float(np.average(per.trial_r, weights=per.n_trials)),
        mean_map_r_mean=float(per.mean_map_r.mean()),
        **{f"{k}_mean": masked_map_summary(v, fit)["mean"] for k, v in maps.items()},
        n_fit_pixels=int(fit.sum()), footprint_spread_px=spread_px,
    )
    summary["pixel_r_stimuli_over_ceiling"] = summary["pixel_r_stimuli_mean"] / summary["noise_ceiling_mean"]

    vessel = brain_background(repo, anchor, np.nanmean(obs_m, 0))
    per.to_csv(run / "per_stimulus.csv", index=False)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(run / "maps.npz", names=np.array(names), obs_mean=obs_m, pred_mean=pred_m,
                        footprint=feet, fit_mask=fit, lut_valid=lut.valid, hull=hull, vessel=vessel, **maps)
    head = (f"{TITLES.get(protocol, protocol)}{' (' + str(prm['test_session']) + ')' if protocol == 'letters' else ''}"
            f"\n{slug}/{layer} · Schira {schira_set} · anchor {anchor} · {window_id}")
    plot_orig_vs_pred(names, obs_m, pred_m, feet, lut.valid, vessel, run / "orig_vs_pred.png", head)
    plot_metrics(per, summary, maps, fit, vessel, run / "metrics.png", head)
    pd.DataFrame(dict(channel=np.arange(weights.shape[1]), weight_mean=weights.mean(0), weight_min=weights.min(0),
                      weight_max=weights.max(0), abs_rank=np.argsort(np.argsort(-np.abs(weights.mean(0)))) + 1)
                 ).sort_values("abs_rank").to_csv(run / "channel_weights.csv", index=False)
    plot_top_channels(top, weights, np.stack(contrib), names, feet & lut.valid, vessel, in_image,
                      run / "top_channels.png", head)
    print(f"Wrote report into {run}")
    return summary


def channel_contributions(x_sel: np.ndarray, model, channels: np.ndarray) -> np.ndarray:
    """What each selected channel adds to the trial-mean prediction: w_c * standardized channel, (len(channels), H, W).

    ``x_sel`` holds only those channels, (trials, len(channels), H, W). The prediction is the sum of these maps over
    all channels plus the intercept.
    """
    z = np.nanmean(np.asarray(x_sel, np.float64), axis=0)
    if model.standardize_features:
        z = (z - model.feature_mean[channels, None, None]) / model.feature_scale[channels, None, None]
    return (np.asarray(model.weights, np.float64)[channels, None, None] * z).astype(np.float32)


# ---------------------------------------------------------------- figures

def _on_brain(ax, vessel, img, show, cmap, norm):
    ax.imshow(vessel, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")     # faded brain
    cmap = matplotlib.colormaps[cmap].with_extremes(bad=(0, 0, 0, 0))                # hidden pixels: brain shows
    ax.imshow(np.ma.masked_where(~show, img), cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])


def plot_orig_vs_pred(names, obs_m, pred_m, feet, lut_valid, vessel, out, head, pairs_per_row=3):
    """Stimulus pixels only, on the faded brain image: measured mean | predicted mean, each on its own scale."""
    register_mapgeog()
    n = len(names)
    nr = int(np.ceil(n / pairs_per_row))
    fig, axes = plt.subplots(nr, 2 * pairs_per_row, figsize=(2.2 * 2 * pairs_per_row, 2.45 * nr + 1.3),
                             squeeze=False, gridspec_kw=dict(wspace=0.04, hspace=0.32))
    for ax in axes.flat:
        ax.axis("off")
    for k in range(n):
        r, c = divmod(k, pairs_per_row)
        for j, (img, show) in enumerate(((obs_m[k], feet[k]), (pred_m[k], feet[k] & lut_valid))):
            ax = axes[r, 2 * c + j]
            ax.axis("on")
            v = img[show & np.isfinite(img)]
            lo, hi = np.percentile(v, [1, 99]) if v.size else (0, 1)
            _on_brain(ax, vessel, img, show, VSD_CMAP, Normalize(lo, hi))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.05 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    for k in range(n):
        r, c = divmod(k, pairs_per_row)
        a, b = axes[r, 2 * c].get_position(), axes[r, 2 * c + 1].get_position()
        fig.text((a.x0 + b.x1) / 2, a.y1 + 0.04 / fig.get_figheight(), names[k], ha="center", va="bottom", fontsize=8)
    cax = fig.add_axes([0.35, 0.18 / fig.get_figheight(), 0.3, 0.12 / fig.get_figheight()])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), VSD_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["low", "high"], fontsize=7)
    fig.suptitle(f"{head}\neach pair: measured (left) | predicted (right) · stimulus pixels on the brain image · "
                 "each map on its own scale", fontsize=8.5, y=1 - 0.08 / fig.get_figheight(), va="top")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_metrics(per, summary, maps, fit, vessel, out, head):
    """Top: the three pixel-r maps on the brain image. Bottom: per-stimulus spatial r and the summary numbers."""
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.35, wspace=0.18,
                          left=0.06, right=0.97, top=0.86, bottom=0.2)
    norm = Normalize(-1, 1)
    for j, (k, lab) in enumerate((("pixel_r_trials", "pixel r across test trials"),
                                  ("pixel_r_stimuli", "pixel r across stimulus means"),
                                  ("noise_ceiling", "noise ceiling (odd vs even trials)"))):
        ax = fig.add_subplot(gs[0, j])
        _on_brain(ax, vessel, maps[k], fit & np.isfinite(maps[k]), "RdBu_r", norm)
        ax.set_title(f"{lab}\nmean {summary[k + '_mean']:.3f}", fontsize=9)
        ax.set_xlim(*_bbox(fit)[1]); ax.set_ylim(*_bbox(fit)[0][::-1])
    fig.colorbar(ScalarMappable(norm, "RdBu_r"), ax=fig.axes[:3], fraction=0.015, pad=0.01).ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, :2])
    x = np.arange(len(per))
    ax.bar(x - 0.2, per.trial_r, 0.4, label="trial spatial r (mean over trials)", color="#4c72b0")
    ax.bar(x + 0.2, per.mean_map_r, 0.4, label="mean-map spatial r", color="#dd8452")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, per.stimulus, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Pearson r", fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=7, frameon=False)
    ax.set_ylim(min(-0.2, per[["trial_r", "mean_map_r"]].min().min() - 0.05), 1)
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    lines = [f"{lab:<20s} {summary[k]:6.3f}" for k, lab in METRICS]
    lines += [f"{'pixel r / ceiling':<20s} {summary['pixel_r_stimuli_over_ceiling']:6.3f}", "",
              f"{summary['n_stimuli']} stimuli, {summary['n_test_trials']} test trials",
              f"{summary['n_fit_pixels']} pixels (LUT area in hull)"]
    ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.5, va="top")
    fig.suptitle(head, fontsize=9.5)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _bbox(mask, pad=3):
    r, c = np.nonzero(mask)
    return (max(r.min() - pad, 0) - 0.5, r.max() + pad + 0.5), (max(c.min() - pad, 0) - 0.5, c.max() + pad + 0.5)


def _ink_box(grey: np.ndarray, pad: int = 22):
    vals, counts = np.unique(grey.round(), return_counts=True)
    r, c = np.nonzero(np.abs(grey - vals[counts.argmax()]) > 1)
    if r.size == 0:
        return (0, 224), (0, 224)
    side = max(np.ptp(r), np.ptp(c)) + 2 * pad                                  # square crop around the ink
    side = min(side, 224)
    rc, cc = (r.min() + r.max()) / 2, (c.min() + c.max()) / 2
    r0, c0 = np.clip(rc - side / 2, 0, 224 - side), np.clip(cc - side / 2, 0, 224 - side)   # stay inside the image
    return (r0, r0 + side), (c0, c0 + side)


def plot_top_channels(top, weights, contrib, names, show, vessel, in_image, out, head):
    """What the most influential channels detect, and what they add to the prediction.

    Left: weight of each top channel (bar = mean over folds, line = min..max over folds; red = more channel -> higher
    predicted VSD, blue = lower). Then, per stimulus, two cells per channel:
      in the image  - where on the stimulus this channel fires (its activation over the faded stimulus; one scale
                      per channel), i.e. what kind of feature it is: edges of one orientation, filled areas, corners...
      on the brain  - what it adds to the prediction there (weight x standardized channel, one scale for the grid).
    """
    cols = sorted(in_image)
    nr, nc = len(top), len(cols)
    vals = np.concatenate([contrib[k][:, show[k]].ravel() for k in cols])
    lim = float(np.nanpercentile(np.abs(vals), 99)) if vals.size else 1.0
    norm = Normalize(-lim, lim)
    act_max = [max(float(in_image[k][1][i].max()) for k in cols) or 1.0 for i in range(nr)]
    fig = plt.figure(figsize=(2.3 + 2.9 * nc, 1.45 * nr + 1.7))
    ratios = [1.7] + [1, 1, 0.18] * nc
    gs = fig.add_gridspec(nr, len(ratios), width_ratios=ratios, wspace=0.04, hspace=0.1,
                          left=0.03, right=0.93, top=1 - 1.15 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
    scale = 10.0 ** np.floor(np.log10(np.abs(weights).max() or 1.0))
    w = weights[:, top] / scale
    axw = fig.add_subplot(gs[:, 0])
    yy = np.arange(nr)
    axw.barh(yy, w.mean(0), color=np.where(w.mean(0) > 0, "#c44e52", "#4c72b0"), height=0.6)
    if len(weights) > 1:
        axw.hlines(yy, w.min(0), w.max(0), color="k", lw=0.8)
    axw.axvline(0, color="k", lw=0.6)
    axw.set_yticks(yy, [f"ch {c}" for c in top], fontsize=8)
    axw.set_ylim(nr - 0.5, -0.5)
    axw.set_xlabel(f"weight (x {scale:.0e}, per standardized channel)", fontsize=7)
    axw.tick_params(axis="x", labelsize=7)
    rb, cb = _bbox(show[cols].any(0), pad=4)
    for j, k in enumerate(cols):
        grey, raw = in_image[k]
        (r0, r1), (c0, c1) = _ink_box(grey)
        for i in range(nr):
            ax = fig.add_subplot(gs[i, 1 + 3 * j])
            ax.imshow(grey, cmap="gray", vmin=-120, vmax=330, extent=(0, 224, 224, 0))       # faded stimulus
            a = raw[i] / act_max[i]
            ax.imshow(np.ma.masked_less(a, 0.05), cmap="magma", vmin=0, vmax=1, alpha=0.85, extent=(0, 224, 224, 0),
                      interpolation="nearest")
            ax.set_xlim(c0, c1); ax.set_ylim(r1, r0); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title("in the image", fontsize=6.5)
            ax = fig.add_subplot(gs[i, 2 + 3 * j])
            _on_brain(ax, vessel, contrib[k, i], show[k] & np.isfinite(contrib[k, i]), "RdBu_r", norm)
            ax.set_xlim(*cb); ax.set_ylim(*rb[::-1])
            if i == 0:
                ax.set_title("on the brain", fontsize=6.5)
        a, b = fig.axes[-2 * nr].get_position(), fig.axes[-2 * nr + 1].get_position()
        fig.text((a.x0 + b.x1) / 2, a.y1 + 0.3 / fig.get_figheight(), names[k], ha="center", va="bottom", fontsize=7.5)
    cax = fig.add_axes([0.945, 0.55, 0.01, 0.3])
    fig.colorbar(ScalarMappable(Normalize(0, 1), "magma"), cax=cax, ticks=[0, 1]).ax.set_yticklabels(
        ["0", "max"], fontsize=6.5)
    cax.set_title("channel\nactivation", fontsize=6.5)
    cax = fig.add_axes([0.945, 0.12, 0.01, 0.3])
    fig.colorbar(ScalarMappable(norm, "RdBu_r"), cax=cax).ax.tick_params(labelsize=6.5)
    cax.set_title("adds to\nprediction", fontsize=6.5)
    fig.suptitle(f"{head}\ntop {nr} channels by |weight| · in the image: where the channel fires on the stimulus · "
                 "on the brain: weight x standardized channel (prediction = sum over all channels + intercept)",
                 fontsize=8.5, y=1 - 0.08 / fig.get_figheight(), va="top")
    fig.savefig(out, dpi=130)
    plt.close(fig)
