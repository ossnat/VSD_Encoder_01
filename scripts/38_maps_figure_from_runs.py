#!/usr/bin/env python3
"""Measured against predicted mean maps from runs that saved ``maps.npz`` (scripts 20 / 21: global channel ridge).

Same layout as script 37 (``src/evaluation/maps_figure``). Each ``--run-dir`` is one column (its ``pred_mean``); the
measured column is the first run's ``obs_mean``; the mask is the first run's ``fit_mask``. All runs must hold the same
measured maps (checked), i.e. the same targets, stimuli and mask. Use it to compare layers, e.g. letters or block1.

Example::

  scripts/py scripts/38_maps_figure_from_runs.py --run-dir RUN_BLOCK1 RUN_BLOCK1_PREPOOL --label block1 block1_prepool \\
    --out OUT_DIR --cmap mapgeog --name letters --title "Letters, global channel ridge"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.evaluation.maps_figure import plot_maps_grid
from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--label", nargs="+", required=True, help="column title per run")
    ap.add_argument("--stimuli", nargs="*", default=None, help="rows, in order (default: all in the first run)")
    ap.add_argument("--exclude", nargs="*", default=[], help="stimuli to leave out")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True, help="file name stem")
    ap.add_argument("--title", default="")
    ap.add_argument("--cmap", choices=("RdBu_r", VSD_CMAP), default=VSD_CMAP)
    args = ap.parse_args()
    if len(args.label) != len(args.run_dir):
        raise SystemExit("one --label per --run-dir")
    runs = [r if r.is_absolute() else repo / r for r in args.run_dir]
    out = args.out if args.out.is_absolute() else repo / args.out
    out.mkdir(parents=True, exist_ok=True)
    data = [np.load(r / "maps.npz") for r in runs]
    names = [str(n) for n in data[0]["names"]]
    for r, d in zip(runs[1:], data[1:]):
        if [str(n) for n in d["names"]] != names or not np.allclose(d["obs_mean"], data[0]["obs_mean"], equal_nan=True):
            raise SystemExit(f"{r} holds different measured maps than {runs[0]}")
    rows = [s for s in (args.stimuli or names) if s not in set(args.exclude)]
    idx = {n: i for i, n in enumerate(names)}
    measured = {s: data[0]["obs_mean"][idx[s]] for s in rows}
    columns = [(lab.replace("\\n", "\n"), {s: d["pred_mean"][idx[s]] for s in rows}) for lab, d in zip(args.label, data)]
    mask = data[0]["fit_mask"].astype(bool)
    f = out / f"maps_measured_vs_predicted__{args.cmap}__{args.name}.png"
    plot_maps_grid(rows, measured, columns, mask, f, cmap=args.cmap, title=args.title)
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
