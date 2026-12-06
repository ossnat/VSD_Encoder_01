#!/usr/bin/env python3
"""One held-out stimulus across several runs: measured | predicted | difference, one row per run, one colour scale.

Reads each run's ``maps.npz`` and ``per_stimulus.csv`` (script 28); nothing is refit. Meant for comparing runs that
differ in one thing (e.g. the session registration): the measured map changes too when the registration changes,
because every session's maps are warped onto the anchor camera before averaging.

Example::

  scripts/py scripts/34_plot_stimulus_across_runs.py --stimulus black_triangle_contour_0.8 \\
    --run-dir RUN_A RUN_B --labels "registration: script 14" "registration: raw blank rigid" --out fig.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm

from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP, register_mapgeog


def _r(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    m = m & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else np.nan


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stimulus", required=True)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = [r if r.is_absolute() else repo / r for r in args.run_dir]
    labels = args.labels or [r.name for r in runs]

    rows = []
    for run in runs:
        d = np.load(run / "maps.npz")
        names = [str(n) for n in d["names"]]
        k = names.index(args.stimulus)
        per = pd.read_csv(run / "per_stimulus.csv").set_index("stimulus").loc[args.stimulus]
        area = d["lut_valid"] & np.isfinite(d["obs_mean"]).all(axis=0)
        rows.append(dict(obs=d["obs_mean"][k], pred=np.where(area, d["pred_mean"][k], np.nan), area=area,
                         fit=d["fit_mask"], foot=d["footprint"][k], vessel=d["vessel"], per=per))
    allv = np.concatenate([r["obs"][r["area"]] for r in rows])
    norm = Normalize(float(np.nanpercentile(allv, 2)), float(np.nanpercentile(allv, 99.5)))
    register_mapgeog()
    cmap = matplotlib.colormaps[VSD_CMAP].with_extremes(bad="#d9d9d9")

    fig, axes = plt.subplots(len(rows), 3, figsize=(9.6, 3.2 * len(rows) + 0.8), squeeze=False)
    for i, (r, lab) in enumerate(zip(rows, labels)):
        diff = np.where(r["area"], r["pred"] - r["obs"], np.nan)
        lim = float(np.nanpercentile(np.abs(diff), 99))
        fp_r = _r(r["obs"], r["pred"], r["foot"] & r["fit"])
        panels = [(r["obs"], norm, cmap, "measured (trial mean, whole chamber)"),
                  (r["pred"], norm, cmap, "predicted (own fold)"),
                  (diff, TwoSlopeNorm(0, -lim, lim), "RdBu_r", "predicted − measured")]
        for j, (img, nm, cm, title) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(img, cmap=cm, norm=nm, interpolation="nearest")
            ax.contour(r["foot"], [0.5], colors="k", linewidths=0.7)
            ax.contour(r["fit"], [0.5], colors="#666666", linewidths=0.5, linestyles=":")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j >= 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.ax.tick_params(labelsize=6)
                cb.set_label("VSD signal" if j == 1 else "difference", fontsize=7)
        p = r["per"]
        axes[i, 0].set_ylabel(f"{lab}\n{int(p.n_trials)} trials, {int(p.n_sessions)} sessions\n"
                              f"trial r {p.trial_r:.3f} · mean-map r {p.mean_map_r:.3f}\n"
                              f"mean-map r in footprint {fp_r:.3f}", fontsize=8)
    fig.suptitle(f"{args.stimulus}: same model, different session registration\n"
                 "black line = stimulus footprint (+6 px), dotted = fit mask; grey = outside the Schira area (predicted) or the chamber (measured); measured and predicted share one colour scale",
                 fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
