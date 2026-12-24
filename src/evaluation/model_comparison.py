"""Fair comparison of readout-comparison runs (script 35): the same per-pixel intercept for every model.

Why: the readouts differ in their intercept. Local, flattened, gain (and the average-map baseline) have one intercept
per pixel, so their predictions contain the average training map; the global ridge has a single intercept, so its
predictions are the stimulus-driven part on a flat background. Scores then partly measure the intercept, not the model.

Fix (no refit): every model gets the per-pixel intercept that least squares would give it with its weights fixed,
i.e. its prediction is shifted per pixel so that its mean over the fold's training trials equals the measured mean
there (the training mean map ``M``)::

    fair prediction = yhat - mean_train(yhat) + M

For readouts whose features and targets are centred per pixel (local, flattened, average map) ``mean_train(yhat)``
is ``M`` already, so nothing changes; the global ridge and the gain readout are shifted. Two views are scored:

* **mean map added** (``added``): measured ``y`` against the fair prediction.
* **mean map removed** (``removed``): ``y - M`` against ``yhat - mean_train(yhat)``: only the stimulus-evoked part,
  on a clean background. The average-map baseline predicts 0 here, so it has no score.

``M`` and ``mean_train(yhat)`` come from the run's prediction files (``y_train_mean``, ``yhat_train_mean``, saved by
script 35); runs written before that use the average-map run's prediction of the same fold as ``M`` (it is ``M``) and
are accepted only for readouts centred per pixel.

Per-stimulus footprint scores: the same mask for every model, the stimulus's Schira footprint
(``report.stimulus_footprint``, ink projected through the lookup table, widened by ``spread_px``) inside the fit
pixels. In it: the mean of the pooled per-pixel r's (computed over all test trials of all stimuli), and the spatial r
of the stimulus's mean map and of its single trials.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.evaluation.readout_metrics import _r_rows, compute_metrics

CENTRED_PER_PIXEL = {"local", "flattened", "mean_map", "factorized"}


def load_run_folds(run: Path, stimuli: list[str]) -> dict:
    """{stimulus: dict(y, yhat, y_train_mean or None, yhat_train_mean or None)} for the given held-out stimuli."""
    out = {}
    for s in stimuli:
        f = run / "predictions" / f"stimulus__{s}.npz"
        if not f.is_file():
            raise SystemExit(f"{run.name}: no fold for {s}")
        d = np.load(f, allow_pickle=True)
        out[s] = dict(y=d["y"].astype(np.float64), yhat=d["yhat"].astype(np.float64),
                      y_train_mean=d["y_train_mean"].astype(np.float64) if "y_train_mean" in d.files else None,
                      yhat_train_mean=(d["yhat_train_mean"].astype(np.float64) if "yhat_train_mean" in d.files
                                       else None))
    return out


def fair_predictions(runs: dict[str, Path], mean_map_run: Path, stimuli: list[str]):
    """Returns (y, stim, M per trial, {label: (yhat_fair, yhat_centred)}, {label: readout}, checks)."""
    ref = load_run_folds(mean_map_run, stimuli)
    m_fold = {s: ref[s]["yhat"][0] for s in stimuli}                      # the training mean map of each fold
    y = np.concatenate([ref[s]["y"] for s in stimuli])
    stim = np.concatenate([np.full(len(ref[s]["y"]), s) for s in stimuli])
    m_trial = np.concatenate([np.repeat(m_fold[s][None], len(ref[s]["y"]), 0) for s in stimuli])
    preds, kinds, checks = {}, {}, []
    for label, run in runs.items():
        readout = str(yaml.safe_load((run / "params.yaml").read_text())["readout"])
        folds = load_run_folds(run, stimuli)
        fair, centred = [], []
        for s in stimuli:
            f = folds[s]
            if not np.allclose(f["y"], ref[s]["y"], atol=1e-7):
                raise SystemExit(f"{run.name}: measured test trials differ from {mean_map_run.name} for {s}")
            if f["y_train_mean"] is not None:
                checks.append(float(np.max(np.abs(f["y_train_mean"] - m_fold[s]))))
            if f["yhat_train_mean"] is not None:
                yhm = f["yhat_train_mean"]
            elif readout in CENTRED_PER_PIXEL:
                yhm = m_fold[s]
            else:
                raise SystemExit(f"{run.name} ({readout}) has no yhat_train_mean: rerun it with script 35")
            centred.append(f["yhat"] - yhm[None])
            fair.append(f["yhat"] - yhm[None] + m_fold[s][None])
        preds[label] = (np.concatenate(fair), np.concatenate(centred))
        kinds[label] = readout
    return y, stim, m_trial, preds, kinds, checks


def footprint_scores(y, yh, stim, footprints: dict, pixel_r: np.ndarray) -> list[dict]:
    """Per stimulus, inside its footprint (bool over the fit pixels): mean pooled pixel r, mean-map r, trial r."""
    rows = []
    for s, fp in footprints.items():
        g = stim == s
        rec = dict(stimulus=s, n_footprint_px=int(fp.sum()))
        if fp.sum() < 3:
            rows.append(rec)
            continue
        rec["pixel_r_trials_in_footprint"] = float(np.nanmean(pixel_r[fp]))
        obs, pred = y[g][:, fp], yh[g][:, fp]
        rec["mean_map_r_in_footprint"] = float(_r_rows(obs.mean(0)[None], pred.mean(0)[None])[0])
        rec["trial_r_in_footprint"] = float(np.nanmean(_r_rows(obs, pred)))
        rows.append(rec)
    return rows


def score_view(y, yh, stim, footprints):
    """compute_metrics plus the footprint scores; None when the prediction is constant (no stimulus-driven part)."""
    if np.allclose(yh, 0.0):
        return None
    res = compute_metrics(y, yh, stim)
    pix = res["pixels"]["pixel_r_trials"]
    res["footprint"] = footprint_scores(y, yh, stim, footprints, pix)
    res["pixel_r_trials_map"] = pix
    res["pixel_r_stimuli_map"] = res["pixels"]["pixel_r_stimuli"]
    return res

