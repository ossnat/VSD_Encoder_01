#!/usr/bin/env python3
"""Fair model comparison of readout-comparison runs (script 35): same per-pixel intercept, per-stimulus footprints.

See ``src/evaluation/model_comparison.py`` for the intercept fix and the two views (mean map added / removed).

Writes into ``--out`` (default ``experiments/Model_Comparison/<model>_<layer>``):
  * ``summary__added.csv``, ``summary__removed.csv``: the four r's and ceilings per model.
  * ``footprint__added.csv``, ``footprint__removed.csv``: per stimulus and model, inside the stimulus's footprint:
    mean pooled pixel r (trials), mean-map spatial r, trial spatial r.
  * ``pixel_r_maps__{added,removed}.png``: per-pixel r maps, one column per model; row 1 pixel r (trials) on all fit
    pixels, row 2 pixel r (stimuli), then per stimulus the pixel r (trials) map inside that stimulus's footprint.
  * ``maps__removed__{RdBu_r,mapgeog}.png``, ``maps__added__mapgeog.png``: measured vs predicted mean maps.
  * ``results.html`` / ``results.pdf``: the tables.

Example::

  scripts/py scripts/39_model_comparison.py --run global=RUN_G local=RUN_L flattened=RUN_F gain=RUN_GAIN \\
    --mean-map-run RUN_MEAN_MAP
"""
from __future__ import annotations

import argparse
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.maps_figure import plot_maps_grid
from src.evaluation.model_comparison import fair_predictions, score_view
from src.evaluation.readout_metrics import METRICS
from src.paths import project_root, resolve_data_path
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config
from src.schira_encoding.io import resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.report import stimulus_footprint
from src.schira_encoding.schema import lut_path
from src.stimuli.identity import attach_stimulus_ids

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LABELS = {  # the names used on the poster (Methods, Figure 3); parameter counts without intercepts
    "global": "shared weights\n(C)",
    "gain": "shared weights + gain\n(C+V)",
    "local": "pixel-wise weights\n(V·C)",
    "flattened": "full linear map\n(V·C·H·W)",
    "factorized": "factorized map\n(V·(H·W+C))",
    "mean_map": "average map\n(no image)"}
SIX = ["black_bar_vertical_1", "black_bar_horizontal_1", "black_triangle_contour_0.8", "black_circle_contour_0.3",
       "black_circle_contour_0.6", "white_filled_circle_0.8"]


def _yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text()) or {}


def footprints_for(stimuli, cfg, repo, fit_px, spread_px) -> dict:
    """{stimulus: bool over the fit pixels}: Schira footprint of the stimulus images of its trials."""
    win = _yaml(repo / cfg["window_config"])
    monkey, anchor, spatial = str(cfg["monkey"]), str(cfg["anchor_session"]), tuple(int(v) for v in cfg["spatial_size"])
    canvas = int(_yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).get("canvas_size", 210))
    out_root = resolve_output_root(cfg["paths"]["schira_encoding_root"], repo)
    lut = SchiraLUT.load(lut_path(out_root, monkey, schira_set=str(cfg["schira_set"]), anchor_session=anchor,
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    pairs = pd.read_parquet(encoding_pairs_manifest_path(
        resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), monkey, str(win["window_id"])))
    pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists].copy())
    out = {}
    for s in stimuli:
        paths = pairs.loc[pairs.stimulus_id.astype(str) == s, "image_path"].unique()
        out[s] = stimulus_footprint(paths, lut, repo, spread_px)[fit_px]
    return out


def to_map(v, px):
    m = np.full(px.shape, np.nan, np.float32)
    m[px] = v
    return m


def pixel_r_figure(res: dict, labels: list[str], px, footprints, stimuli, out: Path, title: str) -> None:
    rr, cc = np.nonzero(px)
    r0, r1, c0, c1 = max(rr.min() - 3, 0), rr.max() + 4, max(cc.min() - 3, 0), cc.max() + 4
    rows = [("pixel r (trials)\nall fit pixels", "pixel_r_trials_map", None),
            ("pixel r (stimuli)\nall fit pixels", "pixel_r_stimuli_map", None)] + \
           [(s.replace("_", " ") + "\npixel r (trials) in footprint", "pixel_r_trials_map", s) for s in stimuli]
    fig, axes = plt.subplots(len(rows), len(labels), figsize=(2.0 * len(labels) + 1.2, 1.75 * len(rows) + 1.0),
                             squeeze=False)
    im = None
    for j, lab in enumerate(labels):
        for i, (rname, key, s) in enumerate(rows):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(rname, fontsize=7.5)
            if i == 0:
                ax.set_title(LABELS.get(lab, lab), fontsize=8.5)
            r = res.get(lab)
            if r is None:
                ax.text(0.5, 0.5, "no stimulus-driven\nprediction", ha="center", va="center", fontsize=7,
                        transform=ax.transAxes)
                continue
            v = np.asarray(r[key], np.float64)
            shown = v.copy()
            if s is not None:
                shown[~footprints[s]] = np.nan
            m = to_map(shown, px)[r0:r1, c0:c1]
            im = ax.imshow(m, cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
            ax.contour(px[r0:r1, c0:c1].astype(float), [0.5], colors="0.5", linewidths=0.5)
            val = np.nanmean(v if s is None else v[footprints[s]])
            ax.text(0.03, 0.04, f"mean {val:.2f}", transform=ax.transAxes, fontsize=7,
                    bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.2))
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Pearson r")
    w, h = fig.get_size_inches()
    text = textwrap.fill(title, width=int(w * 12))
    fig.suptitle(text, fontsize=9.5, y=1 - 0.1 / h, va="top")
    fig.subplots_adjust(top=1 - (0.1 + 0.17 * (text.count("\n") + 1) + 0.45) / h, bottom=0.15 / h,
                        left=0.75 / w, right=0.88, hspace=0.12, wspace=0.05)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def html_tables(out: Path, summaries: dict, feet: dict, labels: list[str], n: dict, spread_px: int) -> None:
    names = {k: LABELS.get(k, k).replace("\n", " ") for k in labels}

    def summary_table(view):
        df = summaries[view]
        head = "".join(f"<th>{lab}<br><span class='c'>ceiling {df.iloc[0][k + '_ceiling']:.3f}</span></th>"
                       for k, lab in METRICS)
        body = ""
        for lab in labels:
            row = df[df.model == lab]
            if row.empty:
                body += f"<tr><th>{names[lab]}</th><td colspan='4' class='c'>no stimulus-driven prediction</td></tr>"
                continue
            r = row.iloc[0]
            body += f"<tr><th>{names[lab]}</th>" + "".join(
                f"<td class='num'>{r[k]:.3f}<br><span class='c'>{r[k] / r[k + '_ceiling']:.0%} of ceiling</span></td>"
                for k, _ in METRICS) + "</tr>"
        return f"<table><thead><tr><th>model</th>{head}</tr></thead><tbody>{body}</tbody></table>"

    def foot_table(view, key):
        df = feet[view]
        ph = "".join(f"<th>{names[lab]}</th>" for lab in labels)
        body = ""
        for s, g in df.groupby("stimulus", sort=False):
            vals = g.set_index("model")[key]
            cells = "".join(f"<td class='num'>{vals[lab]:.2f}</td>" if lab in vals.index and np.isfinite(vals[lab])
                            else "<td class='c'>—</td>" for lab in labels)
            body += f"<tr><th>{s.replace('_', ' ')}</th><td class='num'>{int(g.n_footprint_px.iloc[0])}</td>{cells}</tr>"
        return f"<table><thead><tr><th>stimulus</th><th>px</th>{ph}</tr></thead><tbody>{body}</tbody></table>"

    css = """@page { size: A4 landscape; margin: 7mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 7.6pt; color: #1a1a1a; margin: 0; }
h1 { font-size: 12.5pt; margin: 0 0 3px 0; } h2 { font-size: 9.5pt; margin: 8px 0 3px 0; }
.sub, .c { color: #666; } .c { font-size: 7pt; }
table { border-collapse: collapse; width: 100%; margin-bottom: 3px; }
th, td { border: 1px solid #c8c8c8; padding: 2px 4px; vertical-align: top; text-align: left; }
thead th { background: #eef1f5; } tbody th { background: #f7f7f7; }
td.num { text-align: right; font-variant-numeric: tabular-nums; } .two { display: flex; gap: 10px; }
.two > div { flex: 1; } .page { page-break-before: always; }"""
    intro = (f"VGG16 block2 · leave one stimulus out · {n['stimuli']} held-out shapes, {n['trials']} test trials, "
             f"{n['pixels']} fit pixels · every model given the same per-pixel intercept: prediction − its mean over "
             "the fold's training trials + the measured training mean map.")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Model comparison</title><style>{css}</style></head><body>
<h1>Model comparison: same per-pixel intercept for every model</h1><p class="sub">{intro}</p>
<div class="two"><div><h2>Mean map removed (stimulus-evoked part only)</h2>{summary_table('removed')}</div>
<div><h2>Mean map added to every model</h2>{summary_table('added')}</div></div>
<p class="c">Average-map baseline: predicts 0 once the mean map is removed (no score); with the mean map added its pixel
r's are negative by construction (its leave-one-out mean is lower when the held-out stimulus is strong).</p>
<h2>Inside each stimulus's footprint (Schira projection of the stimulus, widened by {spread_px} px; same mask for every
model) · mean map removed</h2>
<div class="two"><div><h2>Mean pixel r (trials) in the footprint</h2>{foot_table('removed', 'pixel_r_trials_in_footprint')}</div>
<div><h2>Mean-map spatial r in the footprint</h2>{foot_table('removed', 'mean_map_r_in_footprint')}</div></div>
<p class="c">Pixel r (trials) is computed per pixel over all test trials of all stimuli, then averaged over the pixels of
the stimulus's footprint; "px" = footprint pixels inside the fit pixels.</p>
<div class="page"><h2>Inside each footprint · mean map added</h2>
<div class="two"><div><h2>Mean pixel r (trials) in the footprint</h2>{foot_table('added', 'pixel_r_trials_in_footprint')}</div>
<div><h2>Mean-map spatial r in the footprint</h2>{foot_table('added', 'mean_map_r_in_footprint')}</div></div></div>
</body></html>"""
    (out / "results.html").write_text(html)
    if Path(CHROME).exists():
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out / 'results.pdf'}", (out / "results.html").as_uri()],
                       check=True, capture_output=True)


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_set_arg(ap)
    ap.add_argument("--run", nargs="+", default=None,
                    help="label=RUN_DIR (column order); default: global, local, flattened, gain of --run-set")
    ap.add_argument("--mean-map-run", type=Path, default=None,
                    help="average-map run (gives the training mean map); default: that of --run-set")
    ap.add_argument("--stimuli", nargs="*", default=None, help="held-out stimuli (default: those of the first run)")
    ap.add_argument("--figure-stimuli", nargs="*", default=SIX, help="rows of the maps figures")
    ap.add_argument("--config", type=Path, default=None, help="encoding config of the runs (default: that of --run-set)")
    ap.add_argument("--spread-px", type=int, default=6, help="footprint widening (camera px), as the run report")
    ap.add_argument("--out", type=Path, default=None, help="default: experiments/Model_Comparison/<run set>")
    args = ap.parse_args()

    def path(p):
        p = Path(p)
        return p if p.is_absolute() else repo / p

    args.config = args.config or set_config(repo, args.run_set)
    args.out = args.out or out_dir(repo, args.run_set)
    runs = ({k: path(v) for k, v in (a.split("=", 1) for a in args.run)} if args.run else
            {k: run_dir(repo, args.run_set, k) for k in ("global", "local", "flattened", "gain")})
    mm_run = path(args.mean_map_run) if args.mean_map_run else run_dir(repo, args.run_set, "mean_map")
    runs_all = {**runs, "mean_map": mm_run}
    out = path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(runs.values()))
    stimuli = args.stimuli or sorted(f.stem.replace("stimulus__", "") for f in (first / "predictions").glob("*.npz"))
    px = np.load(first / "fit_pixels.npy")
    for r in runs_all.values():
        if not np.array_equal(px, np.load(r / "fit_pixels.npy")):
            raise SystemExit(f"{r.name}: different fit pixels")

    y, stim, m_trial, preds, kinds, checks = fair_predictions(runs_all, mm_run, stimuli)
    if checks:
        print(f"check: max |saved training mean - average-map run's mean| = {max(checks):.2e}")
    feet = footprints_for(stimuli, _yaml(args.config), repo, px, args.spread_px)
    labels = list(runs_all)
    n = dict(stimuli=len(stimuli), trials=len(y), pixels=int(px.sum()))

    results = {"added": {}, "removed": {}}
    for lab in labels:
        fair, centred = preds[lab]
        results["added"][lab] = score_view(y, fair, stim, feet)
        results["removed"][lab] = score_view(y - m_trial, centred, stim, feet)
    summaries, footdfs = {}, {}
    for view, res in results.items():
        rows, frows = [], []
        for lab in labels:
            r = res[lab]
            if r is None:
                continue
            rows.append({"model": lab, "readout": kinds[lab], **r["summary"]})
            frows += [{"model": lab, **f} for f in r["footprint"]]
        summaries[view] = pd.DataFrame(rows)
        footdfs[view] = pd.DataFrame(frows)
        summaries[view].to_csv(out / f"summary__{view}.csv", index=False)
        footdfs[view].to_csv(out / f"footprint__{view}.csv", index=False)
        cols = ["model"] + [k for k, _ in METRICS]
        print(f"\n== mean map {view}\n" + summaries[view][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        piv = footdfs[view].pivot(index="stimulus", columns="model", values="pixel_r_trials_in_footprint")
        print("mean pixel r (trials) in footprint\n" + piv[[c for c in labels if c in piv]].round(3).to_string())
        pixel_r_figure(res, labels, px, feet, stimuli, out / f"pixel_r_maps__{view}.png",
                       f"Per-pixel r, one column per model · mean map {view} · rows 3+: the stimulus's footprint "
                       f"(Schira projection, +{args.spread_px} px)")
    html_tables(out, summaries, footdfs, labels, n, args.spread_px)

    rows = list(args.figure_stimuli)
    full_feet = {s: (lambda v: v.astype(bool))(to_map(feet[s].astype(np.float32), px) > 0.5) for s in rows}

    def mean_maps(v):
        return {s: to_map(v[stim == s].mean(0), px) for s in rows}

    notes = {s: f"n = {(stim == s).sum()} trials" for s in rows}
    model_labels = [lab for lab in labels if lab != "mean_map"]
    for cmap in ("RdBu_r", "mapgeog"):
        plot_maps_grid(rows, mean_maps(y - m_trial), [(LABELS.get(l, l), mean_maps(preds[l][1])) for l in model_labels],
                       px, out / f"maps__removed__{cmap}.png", cmap=cmap, offset=0.0, outlines=full_feet,
                       row_notes=notes, unit_label="ΔF/F0 × 1e4",
                       measured_title="measured − training mean\n(mean of test trials)",
                       title="Mean map removed from data and from every model (stimulus-evoked part) · VGG16 block2 · "
                             "black outline = stimulus footprint")
    plot_maps_grid(rows, mean_maps(y), [(LABELS.get(l, l), mean_maps(preds[l][0])) for l in labels], px,
                   out / "maps__added__mapgeog.png", cmap="mapgeog", outlines=full_feet, row_notes=notes,
                   title="Mean map added to every model (same per-pixel intercept for all) · VGG16 block2 · "
                         "black outline = stimulus footprint")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
