"""Shared report for readout-comparison runs (script 35): the same four r's and noise ceilings for every readout.

Reads only a run's ``predictions/*.npz`` (measured and predicted held-out trials on the run's ``fit_pixels.npy``),
so every readout is scored by the same code on the same pixels. Metrics and ceilings: ``readout_metrics``.

``report_run(run)`` writes into the run folder: ``summary.json``, ``per_stimulus.csv``, ``maps.npz`` (per-pixel r and
ceiling maps, measured and predicted stimulus means) and ``metrics.png``.
``compare_runs(runs, out_dir)`` writes ``comparison.csv`` and ``comparison.png`` (one bar group per metric, ceiling
marked; pixel r maps of each readout).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.evaluation.readout_metrics import METRICS, compute_metrics

READOUT_LABELS = {
    "global": "Schira + CNN, global channel ridge (C+1)",
    "local": "Schira + CNN, local ridge (V·C)",
    "flattened": "ridge over CNN, flattened (V·H·W·C)",
    "gain": "Schira + CNN + per-pixel gain (C+V)",
    "schira_residual": "C+1, then ridge over CNN on its residuals",
    "factorized": "CNN, per-pixel channel × spatial map (V·(H·W+C))",
    "mean_map": "baseline: average training map, no image (pixel r's not meaningful)",
}
COLORS = {"global": "#2a78d6", "local": "#e07b39", "flattened": "#4f9a5b", "gain": "#7b5bd6",
          "factorized": "#c2477a", "mean_map": "#8e8e93", "schira_residual": "#1b1b1f"}


def load_predictions(run: Path):
    files = sorted((run / "predictions").glob("*.npz"))
    if not files:
        raise SystemExit(f"no predictions in {run}")
    parts = [np.load(f, allow_pickle=True) for f in files]   # our own files (older ones hold object arrays)
    y = np.concatenate([p["y"] for p in parts])
    yh = np.concatenate([p["yhat"] for p in parts])
    stim = np.concatenate([p["stimulus_id"] for p in parts])
    return y, yh, stim, np.load(run / "fit_pixels.npy"), yaml.safe_load((run / "params.yaml").read_text())


def _to_map(v, mask):
    m = np.full(mask.shape, np.nan, np.float32)
    m[mask] = v
    return m


def report_run(run: Path) -> dict:
    run = Path(run)
    y, yh, stim, px, prm = load_predictions(run)
    res = compute_metrics(y, yh, stim)
    summary = {"run": str(run), "readout": prm["readout"], "model_slug": prm["model_slug"],
               "feature_layer": prm["feature_layer"], "loss_roi": prm["loss_roi"], **res["summary"]}
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    res["per_stimulus"].to_csv(run / "per_stimulus.csv", index=False)
    maps = {k: _to_map(v, px) for k, v in res["pixels"].items()}
    np.savez_compressed(run / "maps.npz", fit_pixels=px, **maps, **res["means"])
    _plot_run(run, summary, res["per_stimulus"], maps, px)
    print("  ".join(f"{lab} {summary[k]:.3f} (ceiling {summary[k + '_ceiling']:.3f})" for k, lab in METRICS))
    return summary


def _plot_run(run, s, per, maps, px):
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    for j, (k, lab) in enumerate((("pixel_r_trials", "pixel r (trials)"), ("pixel_r_trials_ceiling", "its ceiling"),
                                  ("pixel_r_stimuli", "pixel r (stimuli)"), ("pixel_r_stimuli_ceiling", "its ceiling"))):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(maps[k], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        ax.contour(px, [0.5], colors="k", linewidths=0.6)
        ax.set_title(f"{lab}\nmean {np.nanmean(maps[k]):.3f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = fig.add_subplot(gs[1, :3])
    x = np.arange(len(per))
    for off, k, c in ((-0.3, "trial_r", "#4c72b0"), (0.1, "mean_map_r", "#dd8452")):
        ax.bar(x + off, per[k], 0.4, color=c, alpha=0.9, label=k.replace("_", " "), align="edge")
        ax.scatter(x + off + 0.2, per[k + "_ceiling"], marker="_", s=180, color="k", zorder=3)
    ax.scatter([], [], marker="_", s=180, color="k", label="noise ceiling")
    ax.set_xticks(x); ax.set_xticklabels(per.stimulus, rotation=40, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("r"); ax.legend(fontsize=8, ncol=3)
    ax.set_title("per held-out stimulus: spatial r (bars) and noise ceiling (black ticks)", fontsize=9)
    ax = fig.add_subplot(gs[1, 3]); ax.axis("off")
    lines = [f"{'metric':<20s}{'r':>7s}{'ceiling':>9s}{'r/ceil':>8s}"]
    for k, lab in METRICS:
        lines.append(f"{lab:<20s}{s[k]:7.3f}{s[k + '_ceiling']:9.3f}{s[k + '_over_ceiling']:8.2f}")
    lines += ["", f"{s['n_stimuli']} stimuli, {s['n_test_trials']} test trials", f"{s['n_pixels']} pixels"]
    ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.5, va="top")
    fig.suptitle(f"{READOUT_LABELS.get(s['readout'], s['readout'])} · {s['model_slug']}/{s['feature_layer']}\n"
                 f"{run.name} · mask {Path(str(s['loss_roi'])).name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(run / "metrics.png", dpi=120)
    plt.close(fig)


def compare_runs(runs: list[Path], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, maps = [], []
    for run in runs:
        s = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else report_run(run)
        rows.append(s); maps.append(np.load(run / "maps.npz"))
    pxs = [m["fit_pixels"] for m in maps]
    if any(not np.array_equal(pxs[0], p) for p in pxs[1:]):
        print("WARNING: the runs were scored on different pixels")
    df = pd.DataFrame(rows)
    cols = ["readout", "model_slug", "feature_layer", "n_stimuli", "n_test_trials", "n_pixels"]
    for k, _ in METRICS:
        cols += [k, f"{k}_ceiling", f"{k}_over_ceiling"]
    df[cols + ["run"]].to_csv(out_dir / "comparison.csv", index=False)

    fig = plt.figure(figsize=(4 + 3.2 * len(runs), 8.5))
    gs = fig.add_gridspec(2, max(len(runs), 2), height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, :])
    w = 0.8 / len(runs)
    for i, s in enumerate(rows):
        vals = [s[k] for k, _ in METRICS]
        ax.bar(np.arange(4) - 0.4 + (i + 0.5) * w, vals, w, color=COLORS.get(s["readout"], f"C{i}"),
               label=READOUT_LABELS.get(s["readout"], s["readout"]))
        for j, v in enumerate(vals):
            ax.text(j - 0.4 + (i + 0.5) * w, v + (0.01 if v >= 0 else -0.04), f"{v:.2f}", ha="center", fontsize=7)
    ceil = [rows[0][f"{k}_ceiling"] for k, _ in METRICS]
    for j, c in enumerate(ceil):
        ax.hlines(c, j - 0.45, j + 0.45, colors="k", linestyles="--", lw=1)
        ax.text(j + 0.45, c, f" ceiling {c:.2f}", va="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels([lab for _, lab in METRICS])
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("Pearson r"); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("same folds, trials, registered targets and pixels; dashed = noise ceiling", fontsize=9)
    for i, (s, m) in enumerate(zip(rows, maps)):
        a = fig.add_subplot(gs[1, i])
        im = a.imshow(m["pixel_r_trials"], cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
        a.contour(m["fit_pixels"], [0.5], colors="k", linewidths=0.6)
        a.set_title(f"{s['readout']}: pixel r (trials)\nmean {s['pixel_r_trials']:.3f}", fontsize=9)
        a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    fig.suptitle(f"Readout comparison · {rows[0]['model_slug']}/{rows[0]['feature_layer']} · "
                 f"{rows[0]['n_stimuli']} held-out stimuli, {rows[0]['n_test_trials']} test trials, "
                 f"{rows[0]['n_pixels']} pixels", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=120)
    plt.close(fig)
    print(df[cols].to_string(index=False))
    return df
