#!/usr/bin/env python3
"""Readout-comparison runs (script 35) on their shared held-out stimuli: maps figure and results table.

Writes into ``--out``:
  * ``maps_measured_vs_predicted[__<cmap>][__<suffix>].png``: rows = ``--stimuli`` (default: every shared held-out
    stimulus), column 1 the measured mean map over the stimulus's test trials, next columns each run's mean
    predicted map (same fold: the stimulus was left out of that run's training). Layout: ``src/evaluation/maps_figure``.
  * ``summary.csv``: the four r's and ceilings (``readout_metrics``) of every run, recomputed on the held-out stimuli
    that all runs share, so runs with different stimulus lists are compared on the same trials.
  * with ``--table``: ``results_table.html`` and ``.pdf`` (summary, plus mean-map r and trial r per stimulus).

Example::

  scripts/py scripts/37_readout_maps_figure.py --run-dir RUN_A RUN_B ... --out OUT_DIR --cmap mapgeog \\
    --stimuli black_bar_vertical_1 black_bar_horizontal_1 black_triangle_contour_0.8 black_circle_contour_0.3
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.maps_figure import plot_maps_grid
from src.evaluation.readout_metrics import METRICS, compute_metrics
from src.evaluation.readout_report import load_predictions
from src.paths import project_root
from src.plotting_colormaps import VSD_CMAP

SHORT = {"global": "global ridge\n(C+1)", "local": "local ridge\n(V·C)", "flattened": "flattened ridge\n(V·H·W·C)",
         "gain": "global + pixel gain\n(C+V)", "factorized": "channel × space\n(V·(H·W+C))",
         "mean_map": "average map\n(no image)"}
NAMES = {"global": "Global ridge", "local": "Local ridge", "flattened": "Flattened ridge", "gain": "Global + pixel gain",
         "factorized": "Channel × space", "mean_map": "Average-map baseline (no image)"}
PARAMS = {"global": "C = 128", "local": "V·C = 308,608", "flattened": "V·H·W·C ≈ 9.7×10<sup>8</sup>",
          "gain": "C + V = 2,539", "factorized": "V·(H·W + C) = 7,869,504", "mean_map": "V (the map)"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LABELS = {"pixel_r_trials": "pixel r (trials)", "trial_r": "trial spatial r", "mean_map_r": "mean-map r",
          "pixel_r_stimuli": "pixel r (stimuli)"}


def write_table(out: Path, runs, summ: pd.DataFrame, per: dict, pending: list[str], note: str = "") -> None:
    s0 = summ.iloc[0]
    head = "".join(f"<th>{LABELS[k]}<br><span class='c'>ceiling {s0[k + '_ceiling']:.3f}</span></th>"
                   for k, _ in METRICS)
    body = ""
    for _, r in summ.iterrows():
        cells = "".join(f"<td class='num'>{r[k]:.3f}<br><span class='c'>{r[k] / r[k + '_ceiling']:.0%} of ceiling"
                        f"</span></td>" for k, _ in METRICS)
        body += (f"<tr><th>{NAMES.get(r.readout, r.readout)}</th><td>{PARAMS.get(r.readout, '')}</td>"
                 f"<td>{r.alpha}</td>{cells}</tr>")
    for p in pending:
        body += f"<tr><th>{NAMES.get(p, p)}</th><td>{PARAMS.get(p, '')}</td><td colspan='5'>run not finished</td></tr>"
    first = next(iter(per.values())).set_index("stimulus")
    ph = "".join(f"<th>{NAMES.get(k, k)}</th>" for k in per)
    tabs = {}
    for key in ("mean_map_r", "trial_r"):
        rows = ""
        for sid in first.index:
            vals = "".join(f"<td class='num'>{per[k].set_index('stimulus').loc[sid, key]:.2f}</td>" for k in per)
            rows += (f"<tr><th>{sid.replace('_', ' ')}</th><td class='num'>{int(first.loc[sid, 'n_trials'])}</td>"
                     f"{vals}<td class='num c'>{first.loc[sid, key + '_ceiling']:.2f}</td></tr>")
        tabs[key] = rows
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Readout results</title><style>
@page {{ size: A4 landscape; margin: 7mm; }}
body {{ font-family: Arial, Helvetica, sans-serif; font-size: 7.8pt; color: #1a1a1a; margin: 0; }}
h1 {{ font-size: 13pt; margin: 0 0 3px 0; }} h2 {{ font-size: 9.5pt; margin: 8px 0 3px 0; }}
.sub {{ color: #555; margin: 0 0 6px 0; }} .c {{ color: #777; font-size: 7.2pt; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 3px; }}
th, td {{ border: 1px solid #c8c8c8; padding: 2px 4px; vertical-align: top; text-align: left; }}
thead th {{ background: #eef1f5; }} tbody th {{ background: #f7f7f7; font-weight: bold; }}
td.num {{ font-variant-numeric: tabular-nums; text-align: right; }} .two {{ display: flex; gap: 10px; }}
.two > div {{ flex: 1; }} .foot {{ color: #555; font-size: 7.4pt; margin: 2px 0; }}
</style></head><body>
<h1>Readout comparison: results per model</h1>
<p class="sub">VGG16 block2 · leave one stimulus out · {int(s0.n_stimuli)} held-out shapes shared by all runs,
{int(s0.n_test_trials)} test trials · targets registered onto 100718a · {int(s0.n_pixels)} pixels (cleaned hull r ≥ 0.80
∩ lookup table) · penalty chosen on validation stimuli, refit on all training trials.</p>
<table><thead><tr><th>model</th><th>parameters</th><th>penalty (per fold)</th>{head}</tr></thead><tbody>{body}</tbody></table>
<p class="foot">Pixel r's of the average-map baseline are negative by construction (its leave-one-out mean is lower
exactly when the held-out stimulus is strong), so they are not meaningful.</p>
<div class="two"><div><h2>Mean-map spatial r per held-out stimulus</h2>
<table><thead><tr><th>stimulus</th><th>trials</th>{ph}<th>ceiling</th></tr></thead><tbody>{tabs['mean_map_r']}</tbody></table></div>
<div><h2>Trial spatial r per held-out stimulus (mean over trials)</h2>
<table><thead><tr><th>stimulus</th><th>trials</th>{ph}<th>ceiling</th></tr></thead><tbody>{tabs['trial_r']}</tbody></table></div></div>
{f'<p class="foot"><b>Note:</b> {note}</p>' if note else ""}
<p class="foot">Runs: {", ".join(r.name for r in runs)}.</p>
</body></html>"""
    (out / "results_table.html").write_text(html)
    if Path(CHROME).exists():
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out / 'results_table.pdf'}", (out / "results_table.html").as_uri()],
                       check=True, capture_output=True)
        print(f"wrote {out / 'results_table.pdf'}")


def _alpha_text(run: Path) -> str:
    a = pd.read_csv(run / "folds.csv")["alpha"].astype(str)
    return a.iloc[0] if a.nunique() == 1 else f"{a.value_counts().index[0]} ({a.value_counts().iloc[0]}/{len(a)} folds)"


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--stimuli", nargs="*", default=None, help="rows of the figure, in order (default: all shared)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cmap", choices=("RdBu_r", VSD_CMAP), default="RdBu_r")
    ap.add_argument("--suffix", default="", help="added to the figure file name")
    ap.add_argument("--table", action="store_true", help="also write results_table.html / .pdf")
    ap.add_argument("--pending", nargs="*", default=[], help="readouts to list in the table as not finished")
    ap.add_argument("--note", default="", help="a note printed under the table")
    args = ap.parse_args()
    runs = [r if r.is_absolute() else repo / r for r in args.run_dir]
    out = args.out if args.out.is_absolute() else repo / args.out
    out.mkdir(parents=True, exist_ok=True)

    data = [load_predictions(r) for r in runs]           # (y, yh, stim, fit_pixels, params)
    px = data[0][3]
    if any(not np.array_equal(px, d[3]) for d in data[1:]):
        raise SystemExit("runs were scored on different pixels; maps cannot be compared")
    common = sorted(set.intersection(*[set(np.unique(d[2])) for d in data]))
    rows = list(args.stimuli) if args.stimuli else common
    missing = [s for s in rows if s not in common]
    if missing:
        raise SystemExit(f"not held out in every run: {missing}; shared: {common}")

    recs, per = [], {}
    for run, (y, yh, stim, _, prm) in zip(runs, data):
        keep = np.isin(stim, common)
        res = compute_metrics(y[keep], yh[keep], stim[keep])
        recs.append({"readout": prm["readout"], "run": run.name, "alpha": _alpha_text(run), **res["summary"]})
        per[prm["readout"]] = res["per_stimulus"]
    cols = ["readout", "run", "alpha", "n_stimuli", "n_test_trials", "n_pixels"]
    for k, _ in METRICS:
        cols += [k, f"{k}_ceiling"]
    summ = pd.DataFrame(recs)[cols]
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.drop(columns=["run"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.table:
        write_table(out, runs, summ, per, args.pending, args.note)

    def mean_maps(y, stim):
        maps = {}
        for sid in rows:
            m = np.full(px.shape, np.nan, np.float32)
            m[px] = y[stim == sid].mean(0)
            maps[sid] = m
        return maps

    y0, _, s0, _, _ = data[0]
    columns = [(SHORT.get(prm["readout"], prm["readout"]), mean_maps(yh, st)) for (_, yh, st, _, prm) in data]
    name = ("maps_measured_vs_predicted" + ("" if args.cmap == "RdBu_r" else f"__{args.cmap}")
            + (f"__{args.suffix}" if args.suffix else "") + ".png")
    plot_maps_grid(rows, mean_maps(y0, s0), columns, px, out / name, cmap=args.cmap,
                   row_notes={sid: f"n = {(s0 == sid).sum()} trials" for sid in rows},
                   title="Held-out mean maps: measured and predicted by each readout "
                         "(each stimulus left out of training) · VGG16 block2")
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
