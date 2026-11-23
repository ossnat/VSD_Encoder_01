#!/usr/bin/env python3
"""Compare encoding runs (CNN layers, Schira values, anchors) from their reports (script 28 output).

Scans ``<root>/*/<test>/summary.json`` and writes into ``<root>/compare/``:

* ``summary_table.csv``          every run, one row, all metrics
* ``<test>__metrics.png``         per test (leave_stimulus_out, leave_all_letters_out_201118d, ...): the metrics of
                                  every run side by side
* ``<test>__orig_vs_pred.png``    one row per stimulus: measured mean, then each run's prediction (stimulus pixels on
                                  the brain image, each map on its own scale)

Example::

  scripts/py scripts/29_compare_runs.py
  scripts/py scripts/29_compare_runs.py --runs vgg16_imagenet_block1_prepool__anchor-100718a vgg16_imagenet_block2__anchor-100718a
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP, register_mapgeog
from src.schira_encoding.io import resolve_output_root
from src.schira_encoding.report import METRICS, TITLES, _on_brain


def _label(run_name: str, slug: str) -> str:
    return run_name.removeprefix(f"{slug}_").replace("__anchor-", " · ").replace("__schira-", " · ")


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=repo / "configs/schira_encoding/default.yaml")
    ap.add_argument("--runs", nargs="*", help="run folder names to include (default: all with a report)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = resolve_output_root(cfg["paths"]["schira_encoding_root"], repo)
    out = root / "compare"
    out.mkdir(exist_ok=True)

    rows = []
    for f in sorted(root.glob("*/*/summary.json")):
        run, test = f.parent.parent.name, f.parent.name
        if args.runs and run not in args.runs:
            continue
        s = json.loads(f.read_text())
        rows.append({**s, "model": _label(run, s["model_slug"]), "run": run, "test": test})
    if not rows:
        raise SystemExit(f"no summary.json under {root}; run script 28 first")
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary_table.csv", index=False)
    print(table[["model", "test"] + [k for k, _ in METRICS]].to_string(index=False, float_format="%.3f"))

    register_mapgeog()
    for test, g in table.groupby("test"):
        g = g.sort_values("model")
        title = TITLES.get(g.protocol.iloc[0], test) + (f" ({test.rsplit('_', 1)[1]})" if "letters" in test else "")

        # metrics side by side
        fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(METRICS), 3.6))
        w = 0.8 / len(g)
        for i, (_, r) in enumerate(g.iterrows()):
            ax.bar(np.arange(len(METRICS)) + (i - (len(g) - 1) / 2) * w, [r[k] for k, _ in METRICS], w,
                   label=r.model)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(np.arange(len(METRICS)), [lab for _, lab in METRICS], fontsize=8)
        ax.set_ylabel("Pearson r (mean)", fontsize=8); ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)
        ax.set_title(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{test}__metrics.png", dpi=130)
        plt.close(fig)

        # predictions side by side
        data = [np.load(root / r.run / test / "maps.npz") for _, r in g.iterrows()]
        names = [str(n) for n in data[0]["names"]]
        nc = 1 + len(g)
        fig, axes = plt.subplots(len(names), nc, figsize=(2.0 * nc, 2.1 * len(names) + 0.9), squeeze=False,
                                 gridspec_kw=dict(wspace=0.04, hspace=0.25))
        for k, name in enumerate(names):
            cols = [("measured", data[0]["obs_mean"][k], data[0]["footprint"][k])]
            for d, (_, r) in zip(data, g.iterrows()):
                j = [str(n) for n in d["names"]].index(name)
                cols.append((r.model, d["pred_mean"][j], d["footprint"][j] & d["lut_valid"]))
            for j, (lab, img, show) in enumerate(cols):
                ax = axes[k, j]
                v = img[show & np.isfinite(img)]
                lo, hi = np.percentile(v, [1, 99]) if v.size else (0, 1)
                _on_brain(ax, data[0]["vessel"], img, show, VSD_CMAP, Normalize(lo, hi))
                if k == 0:
                    ax.set_title(lab, fontsize=8)
                if j == 0:
                    ax.set_ylabel(name, fontsize=7)
        fig.subplots_adjust(left=0.06, right=0.99, top=1 - 0.75 / fig.get_figheight(),
                            bottom=0.45 / fig.get_figheight())
        cax = fig.add_axes([0.35, 0.15 / fig.get_figheight(), 0.3, 0.1 / fig.get_figheight()])
        cb = fig.colorbar(ScalarMappable(Normalize(0, 1), VSD_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
        cb.ax.set_xticklabels(["low", "high"], fontsize=7)
        fig.suptitle(f"{title}\nstimulus pixels on the brain image · each map on its own scale", fontsize=9,
                     y=1 - 0.08 / fig.get_figheight(), va="top")
        fig.savefig(out / f"{test}__orig_vs_pred.png", dpi=130)
        plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
