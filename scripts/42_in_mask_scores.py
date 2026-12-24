#!/usr/bin/env python3
"""Per-stimulus scores inside the stimulus's footprint, for every model and the average-map baseline.

Same fair predictions as script 39 (every model carries the fold's training mean map M) and the same footprints
(Schira projection of the stimulus, widened by 6 px, inside the fit pixels). For stimulus s with footprint F:

* ``spatial_r``: Pearson r across the pixels of F between the measured mean map of s (mean of its held-out test
  trials) and the model's mean predicted map of s (mean over the same trials). One number per stimulus.
* ``skill_map``: 1 - SSE(model) / SSE(average map) over the pixels of F, on the same mean maps. The average map's
  prediction is M. 0 = no better than the average map, > 0 = better, 1 = perfect, < 0 = worse.
* ``skill_trials``: the same on single trials: sums of squared errors over all test trials of s and all pixels of F.

Pixel r across stimuli (``pixel_r_stimuli``): per pixel, r between the 12 measured stimulus mean values and the 12
predicted ones, mean map M removed from both (the average map then predicts 0, so it has no value). Reported as the
mean over the union of the footprints and over all fit pixels; this is one number per model, not per stimulus.

Writes ``in_mask_scores.csv``, ``pixel_r_stimuli.csv``, ``in_mask_scores.html`` / ``.pdf`` into ``--out``.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.model_comparison import fair_predictions
from src.evaluation.readout_metrics import _r_rows
from src.paths import project_root
from src.evaluation.comparison_runs import add_run_set_arg, out_dir, run_dir, set_config

RUNS = {"global": "global", "local": "local", "flattened": "flattened", "gain": "gain"}   # readouts of --run-set;  # factorized: off until refit (worklog 2026-11-29, item 9)
NAMES = {"global": "shared weights (C)", "gain": "shared weights + gain (C+V)", "local": "pixel-wise weights (V·C)", "flattened": "full linear map (V·C·H·W)", "factorized": "factorized map (V·(H·W+C))", "average map": "average map (no image)"}
STIM = ["black_bar_horizontal_1", "black_bar_vertical_1", "black_circle_contour_0.3", "black_circle_contour_0.6",
        "black_filled_circle_0.3", "black_point_0.05", "black_point_0.1", "black_triangle_contour_0.8",
        "white_circle_contour_0.3", "white_filled_circle_0.3", "white_filled_circle_0.8", "white_point_0.1"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_set_arg(ap)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or out_dir(repo, args.run_set, "in_mask_scores")
    out = out if out.is_absolute() else repo / out
    out.mkdir(parents=True, exist_ok=True)

    runs = {k: run_dir(repo, args.run_set, v) for k, v in RUNS.items()}
    px = np.load(runs["global"] / "fit_pixels.npy")
    y, stim, M, preds, _, _ = fair_predictions(runs, run_dir(repo, args.run_set, "mean_map"), STIM)
    models = {k: preds[k][0] for k in runs} | {"average map": M}

    spec = importlib.util.spec_from_file_location("s39", repo / "scripts/39_model_comparison.py")
    s39 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s39)
    feet = s39.footprints_for(STIM, s39._yaml(set_config(repo, args.run_set)), repo, px, 6)

    rows = []
    for s in STIM:
        g, F = stim == s, feet[s]
        obs_t, base_t = y[g][:, F], M[g][:, F]
        obs, base = obs_t.mean(0), base_t.mean(0)
        sse_base_map, sse_base_tr = ((obs - base) ** 2).sum(), ((obs_t - base_t) ** 2).sum()
        for k, yh in models.items():
            pred_t = yh[g][:, F]
            pred = pred_t.mean(0)
            rows.append(dict(stimulus=s, model=k, n_trials=int(g.sum()), n_px=int(F.sum()),
                             spatial_r=float(_r_rows(obs[None], pred[None])[0]),
                             skill_map=float(1 - ((obs - pred) ** 2).sum() / sse_base_map),
                             skill_trials=float(1 - ((obs_t - pred_t) ** 2).sum() / sse_base_tr)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "in_mask_scores.csv", index=False)

    # pixel r across the 12 stimuli, mean map removed
    union = np.any(np.stack([feet[s] for s in STIM]), 0)
    obs_s = np.stack([(y - M)[stim == s].mean(0) for s in STIM])
    prs = []
    for k in RUNS:
        pred_s = np.stack([preds[k][1][stim == s].mean(0) for s in STIM])
        r = _r_rows(obs_s.T, pred_s.T)
        prs.append(dict(model=k, in_footprints=float(np.nanmean(r[union])), all_pixels=float(np.nanmean(r)),
                        frac_px_r_above_0_58=float(np.mean(r[union] > 0.576))))
    half = [np.stack([(y - M)[(stim == s)][i::2].mean(0) for s in STIM]) for i in (0, 1)]
    r_half = _r_rows(half[0].T, half[1].T)
    prs.append(dict(model="split-half data (reliability)", in_footprints=float(np.nanmean(r_half[union])),
                    all_pixels=float(np.nanmean(r_half)), frac_px_r_above_0_58=float(np.mean(r_half[union] > 0.576))))
    pr = pd.DataFrame(prs)
    pr.to_csv(out / "pixel_r_stimuli.csv", index=False)

    order = list(models)
    tabs = {}
    for key in ("spatial_r", "skill_map", "skill_trials"):
        t = df.pivot(index="stimulus", columns="model", values=key).loc[STIM, order]
        print(f"\n{key}\n" + t.round(2).to_string() + "\nmean  " + t.mean().round(3).to_string().replace("\n", "  "))
        tabs[key] = t
    print("\npixel r across stimuli\n" + pr.round(3).to_string(index=False))

    n = df.drop_duplicates("stimulus").set_index("stimulus")

    def table(key, fmt="{:.2f}"):
        t = tabs[key]
        head = "".join(f"<th>{NAMES[k]}</th>" for k in order)
        body = ""
        for s in STIM:
            best = t.loc[s].drop("average map").max() if key == "spatial_r" else t.loc[s].max()
            cells = "".join(f"<td class='num{' b' if t.loc[s, k] == best else ''}'>{fmt.format(t.loc[s, k])}</td>"
                            for k in order)
            body += (f"<tr><th>{s.replace('_', ' ')}</th><td class='num'>{n.loc[s, 'n_trials']}</td>"
                     f"<td class='num'>{n.loc[s, 'n_px']}</td>{cells}</tr>")
        body += "<tr><th>mean of 12</th><td></td><td></td>" + "".join(
            f"<td class='num'><b>{fmt.format(t[k].mean())}</b></td>" for k in order) + "</tr>"
        return f"<table><thead><tr><th>held-out stimulus</th><th>trials</th><th>px</th>{head}</tr></thead><tbody>{body}</tbody></table>"

    prow = "".join(f"<tr><th>{NAMES.get(r.model, r.model)}</th><td class='num'>{r.in_footprints:.3f}</td>"
                   f"<td class='num'>{r.all_pixels:.3f}</td><td class='num'>{r.frac_px_r_above_0_58:.0%}</td></tr>"
                   for r in pr.itertuples())
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>In-mask scores</title><style>
@page {{ size: A4 landscape; margin: 8mm; }}
body {{ font-family: Arial, Helvetica, sans-serif; font-size: 7.8pt; color: #1a1a1a; margin: 0; }}
h1 {{ font-size: 13pt; margin: 0 0 3px 0; }} h2 {{ font-size: 9.5pt; margin: 8px 0 3px 0; }}
p {{ margin: 2px 0 4px 0; }} table {{ border-collapse: collapse; width: 100%; margin-bottom: 4px; }}
th, td {{ border: 1px solid #c8c8c8; padding: 2px 4px; text-align: left; }} thead th {{ background: #eef1f5; }}
tbody th {{ background: #f7f7f7; }} td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
td.b {{ background: #e3f0dc; font-weight: bold; }} .page {{ break-before: page; }}
</style></head><body>
<h1>Scores inside each stimulus's footprint · VGG16 block2 · leave one stimulus out</h1>
<p>Footprint = the stimulus projected through the Schira lookup table, widened by 6 px (same mask for every model).
Every model carries the same per-pixel intercept (the fold's training mean map M); the average map predicts M.
Green = best in the row.</p>
<h2>(a) Spatial r in the footprint</h2>
<p>Pearson r across the footprint's pixels between the measured mean map of the held-out stimulus (mean of its test
trials) and the model's mean predicted map. Green = best model (the average map is not highlighted).</p>
{table('spatial_r')}
<div class="page"></div>
<h2>(b) Skill against the average map, in the footprint (mean maps)</h2>
<p>1 − SSE(model) / SSE(average map), summed over the footprint's pixels, on the same mean maps. 0 = no better than the
average map, &gt; 0 = better, &lt; 0 = worse. Unlike r it also counts wrong amplitude.</p>
{table('skill_map')}
<h2>(b') Skill against the average map, in the footprint (single trials)</h2>
<p>The same on single trials: squared errors summed over every test trial of the stimulus and every footprint pixel.
Trial noise is in both errors, so values are closer to 0.</p>
{table('skill_trials', '{:.3f}')}
<h2>(c) Pixel r across stimuli (one number per model)</h2>
<p>Per pixel: r between the 12 measured stimulus means and the 12 predicted ones, M removed from both. With 12 points
r &gt; 0.58 is significant at p &lt; 0.05 for a single pixel. Split-half: the same r between the stimulus means of even
and odd trials (how reliable the data is).</p>
<table><thead><tr><th>model</th><th>mean r in the footprints (union)</th><th>mean r, all fit pixels</th>
<th>footprint pixels with r &gt; 0.58</th></tr></thead><tbody>{prow}</tbody></table>
</body></html>"""
    (out / "in_mask_scores.html").write_text(html)
    if Path(CHROME).exists():
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out / 'in_mask_scores.pdf'}", (out / "in_mask_scores.html").as_uri()],
                       check=True, capture_output=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
