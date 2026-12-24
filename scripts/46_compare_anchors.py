#!/usr/bin/env python3
"""Same readout, two anchors: measured vs predicted mean maps and scores per stimulus (registration / Schira change).

Each run is a script-35 run folder with its own config (anchor, Schira set, registration, fit mask). Predictions use
the fair intercept of script 39 (``yhat - mean_train(yhat) + M``, M = the fold's measured training mean map), so a
single-intercept readout (global, C + 1) is shown with the same per-pixel mean as the data.

Per stimulus and run (``scores.csv``):
  * ``n_trials``: held-out test trials.
  * ``footprint_in_mask``: fraction of the stimulus's Schira footprint (ink through the lookup table, not widened) that
    lies inside the fit pixels: 1 = the whole stimulus is fitted and scored.
  * ``mean_map_r`` / ``trial_r``: spatial r over the fit pixels, of the mean maps / per trial (mean over trials).
  * ``mean_map_r_footprint`` / ``trial_r_footprint``: the same inside the footprint widened by ``--spread-px``.
  * ``average_map_r_footprint``: the training mean map M scored like ``mean_map_r_footprint`` (the no-image baseline).

``maps.png``: rows = stimuli; per run the measured mean map and the predicted one, each on its own camera grid and fit
pixels (outside = grey), one colour scale per row and run (from the measured map). Black line: the stimulus footprint
(not widened), drawn also where it leaves the fit pixels.

Example::

    scripts/py scripts/46_compare_anchors.py \\
        --run "anchor 100718a"=configs/schira_encoding/anchor_100718a.yaml:<run folder> \\
        --run "anchor 201118a"=configs/schira_encoding/default.yaml:<run folder>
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

from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.maps_figure import spatial_r
from src.evaluation.model_comparison import load_run_folds
from src.paths import project_root, resolve_data_path
from src.plotting_colormaps import VSD_CMAP, register_mapgeog
from src.schira_encoding.io import resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.report import stimulus_footprint
from src.schira_encoding.schema import lut_path
from src.stimuli.identity import attach_stimulus_ids

STIM = ["black_circle_contour_0.6", "white_filled_circle_0.8", "black_bar_horizontal_1", "black_bar_vertical_1",
        "black_triangle_contour_0.8"]


def _yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text()) or {}


def footprints(cfg: dict, repo: Path, stimuli: list[str], spread_px: int) -> dict[str, np.ndarray]:
    """{stimulus: 2D bool} Schira footprint on this config's anchor grid."""
    win = _yaml(repo / cfg["window_config"])
    spatial = tuple(int(v) for v in cfg["spatial_size"])
    canvas = int(_yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).get("canvas_size", 210))
    lut = SchiraLUT.load(lut_path(resolve_output_root(cfg["paths"]["schira_encoding_root"], repo), str(cfg["monkey"]),
                                  schira_set=str(cfg["schira_set"]), anchor_session=str(cfg["anchor_session"]),
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    pairs = pd.read_parquet(encoding_pairs_manifest_path(
        resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), str(cfg["monkey"]), str(win["window_id"])))
    pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists].copy())
    return {s: stimulus_footprint(pairs.loc[pairs.stimulus_id.astype(str) == s, "image_path"].unique(), lut, repo,
                                  spread_px) for s in stimuli}


def rows_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=CONFIG:RUN_DIR")
    ap.add_argument("--stimuli", nargs="+", default=STIM)
    ap.add_argument("--spread-px", type=int, default=6)
    ap.add_argument("--out", type=Path, default=repo / "experiments/Model_Comparison/anchor_201118a/compare_anchors")
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else repo / args.out
    out.mkdir(parents=True, exist_ok=True)

    runs, records = [], []
    for spec in args.run:
        label, rest = spec.split("=", 1)
        cfg_path, run_dir = rest.split(":", 1)
        cfg = _yaml(repo / cfg_path)
        run = Path(run_dir) if Path(run_dir).is_absolute() else repo / run_dir
        px = np.load(run / "fit_pixels.npy")
        fp0 = footprints(cfg, repo, args.stimuli, 0)
        fpw = footprints(cfg, repo, args.stimuli, args.spread_px)
        folds = load_run_folds(run, args.stimuli)
        maps = {}
        for s in args.stimuli:
            f = folds[s]
            if f["y_train_mean"] is None or f["yhat_train_mean"] is None:
                raise SystemExit(f"{run.name}: no training means in the fold files (rerun it with script 35)")
            m = f["y_train_mean"]
            y, yh = f["y"], f["yhat"] - f["yhat_train_mean"][None] + m[None]          # fair intercept
            inside = fpw[s][px]
            obs, pred = y.mean(0), yh.mean(0)
            records.append(dict(
                run=label, stimulus=s, n_trials=len(y), anchor=cfg["anchor_session"], n_fit_px=int(px.sum()),
                footprint_in_mask=round(float((fp0[s] & px).sum() / max(fp0[s].sum(), 1)), 3),
                mean_map_r=round(spatial_r(obs, pred), 3), trial_r=round(float(np.nanmean(rows_r(y, yh))), 3),
                mean_map_r_footprint=round(spatial_r(obs[inside], pred[inside]), 3),
                trial_r_footprint=round(float(np.nanmean(rows_r(y[:, inside], yh[:, inside]))), 3),
                average_map_r_footprint=round(spatial_r(obs[inside], m[inside]), 3)))
            grid_o, grid_p = np.full(px.shape, np.nan), np.full(px.shape, np.nan)
            grid_o[px], grid_p[px] = obs, pred
            maps[s] = (grid_o, grid_p, fp0[s])
        runs.append((label, px, maps))

    table = pd.DataFrame(records)
    table.to_csv(out / "scores.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns=["anchor", "n_fit_px"]).to_string(index=False))

    # ------------------------------------------------------------------ figure
    register_mapgeog()
    cm = plt.get_cmap(VSD_CMAP).with_extremes(bad="#d9d9d9")
    ncol = 2 * len(runs)
    fig, axes = plt.subplots(len(args.stimuli), ncol, figsize=(2.15 * ncol + 0.6, 2.0 * len(args.stimuli) + 0.9),
                             squeeze=False)
    for j, (label, px, maps) in enumerate(runs):
        rr, cc = np.nonzero(px | np.any([m[2] for m in maps.values()], axis=0))
        r0, r1, c0, c1 = max(rr.min() - 3, 0), rr.max() + 4, max(cc.min() - 3, 0), cc.max() + 4
        for i, s in enumerate(args.stimuli):
            obs, pred, fp = (np.asarray(v, float)[r0:r1, c0:c1] for v in maps[s])
            o, p = (obs - 1) * 1e4, (pred - 1) * 1e4
            vmin, vmax = np.nanpercentile(o, 2), np.nanpercentile(o, 99.5)
            rec = table[(table.run == label) & (table.stimulus == s)].iloc[0]
            for k, (v, name, note) in enumerate([
                    (o, f"{label}\nmeasured", f"n = {rec.n_trials} · in mask {rec.footprint_in_mask:.0%}"),
                    (p, f"{label}\nC+1 predicted", f"r {rec.mean_map_r:.2f} · fp {rec.mean_map_r_footprint:.2f}")]):
                ax = axes[i, 2 * j + k]
                im = ax.imshow(v, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
                ax.contour(fp.astype(float), [0.5], colors="k", linewidths=0.8)
                ax.set_xticks([]); ax.set_yticks([])
                ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=7,
                        bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.2))
                if i == 0:
                    ax.set_title(name, fontsize=8.5)
                if j == 0 and k == 0:
                    ax.set_ylabel(s.replace("_", " "), fontsize=8)
            fig.colorbar(im, ax=axes[i, 2 * j + 1], fraction=0.046, pad=0.03)
    fig.suptitle("C+1 readout (fair intercept) under each anchor. Grey: outside the fit pixels.\n"
                 "Black line: stimulus footprint (Schira). r = mean-map spatial r over the fit pixels;\n"
                 f"fp = the same inside the footprint (+{args.spread_px} px). Colour (F/F0 − 1)×1e4, "
                 "scale per row and anchor from the measured map.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(out / "maps.png", dpi=130)
    plt.close(fig)
    print(f"Wrote {out / 'scores.csv'} and {out / 'maps.png'}")


if __name__ == "__main__":
    main()
