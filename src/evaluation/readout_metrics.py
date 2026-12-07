"""The four Pearson r's used to compare encoding readouts, each with its noise ceiling.

Inputs are the held-out test trials of a leave-one-out run, pooled over folds, on one fixed set of P pixels:
``y`` (n, P) measured, ``yh`` (n, P) predicted, ``stim`` (n,) stimulus id of each trial.

Metrics:

* **pixel r (trials)**    per pixel, r across all n test trials between measured and predicted; mean over pixels.
* **trial spatial r**     per trial, r across the P pixels between measured and predicted; mean over trials.
* **mean-map spatial r**  per stimulus, r across the P pixels between the trial-mean measured and predicted maps;
  mean over stimuli.
* **pixel r (stimuli)**   per pixel, r across the stimulus means between measured and predicted; mean over pixels.

Noise ceiling = the r that the true mean response to each stimulus (the best possible stimulus-driven prediction; all
three readouts predict from the stimulus image only) would reach against the measured data, given the trial noise:

* pixel r (trials):    sqrt(between-stimulus variance / total variance) at each pixel, from the one-way ANOVA
  variance components (unbiased; clipped at 0).
* mean-map spatial r:  sqrt(reliability of the trial-mean map). Reliability from split halves: mean spatial r between
  the two half-means over 50 random splits, Spearman-Brown corrected to the full trial count.
* pixel r (stimuli):   sqrt(reliability of the stimulus means) at each pixel, the same way with r across stimuli.
* trial spatial r:     r(trial, mean of the other trials of its stimulus) / sqrt(reliability of that mean), the
  reliability from the stimulus's split halves (generalized Spearman-Brown to n - 1 trials).

A reliability <= 0 gives a ceiling of 0. Stimuli with fewer than 4 test trials get no ceiling (trial / mean-map).
For weak stimuli the ceilings are small and themselves noisy, so a readout can exceed them for one stimulus.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = (  # key, label
    ("pixel_r_trials", "pixel r (trials)"),
    ("trial_r", "trial spatial r"),
    ("mean_map_r", "mean-map spatial r"),
    ("pixel_r_stimuli", "pixel r (stimuli)"),
)
N_SPLITS = 50
SEED = 0


def _r_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r between matching rows of a and b (n, P) -> (n,), finite entries only."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
    a = a - np.nanmean(a, axis=1, keepdims=True)
    b = b - np.nanmean(b, axis=1, keepdims=True)
    num = np.nansum(a * b, axis=1)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return np.where((ok.sum(axis=1) > 2) & (den > 1e-12), r, np.nan)


def _r_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _r_rows(np.asarray(a).T, np.asarray(b).T)


def reliability_of_mean(r_half, n_half, m):
    """Reliability of a mean of ``m`` trials from the split-half r of two means of ``n_half`` trials each."""
    r_half = np.asarray(r_half, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = r_half / (n_half - (n_half - 1) * r_half)          # single-trial reliability
        return m * rho / (1 + (m - 1) * rho)


def _sqrt0(rel):
    return np.sqrt(np.clip(np.asarray(rel, np.float64), 0, None))


def _random_halves(idx: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    p = rng.permutation(idx)
    h = idx.size // 2
    return p[:h], p[h:2 * h]


def compute_metrics(y: np.ndarray, yh: np.ndarray, stim) -> dict:
    """Summary (dict), per-stimulus table and per-pixel vectors for the four r's and their ceilings."""
    y, yh, stim = np.asarray(y, np.float64), np.asarray(yh, np.float64), np.asarray(stim).astype(str)
    if y.shape != yh.shape or y.shape[0] != stim.size:
        raise ValueError(f"shapes: y {y.shape}, yh {yh.shape}, stim {stim.shape}")
    ids = sorted(np.unique(stim))
    groups = [np.flatnonzero(stim == s) for s in ids]
    rng = np.random.default_rng(SEED)

    # ---- model r's
    trial_r = _r_rows(y, yh)
    pixel_trials = _r_cols(y, yh)
    obs_m = np.stack([np.nanmean(y[g], 0) for g in groups])
    pred_m = np.stack([np.nanmean(yh[g], 0) for g in groups])
    mean_map = _r_rows(obs_m, pred_m)
    pixel_stim = _r_cols(obs_m, pred_m)

    # ---- ceiling: pixel r (trials), one-way ANOVA variance components per pixel
    n_k = np.array([g.size for g in groups], np.float64)
    n, k = y.shape[0], len(groups)
    grand = np.nanmean(y, 0)
    ss_b = (n_k[:, None] * (obs_m - grand) ** 2).sum(0)
    ss_w = sum(((y[g] - obs_m[i]) ** 2).sum(0) for i, g in enumerate(groups))
    ms_b, ms_w = ss_b / max(k - 1, 1), ss_w / max(n - k, 1)
    n0 = (n - (n_k ** 2).sum() / n) / max(k - 1, 1)
    var_b = np.clip((ms_b - ms_w) / n0, 0, None)
    pixel_trials_ceil = _sqrt0(var_b / (var_b + ms_w)) if k > 1 else np.full(y.shape[1], np.nan)

    # ---- split halves: spatial r per stimulus, and r across stimuli per pixel
    half_sp = np.full((N_SPLITS, k), np.nan)
    half_px = np.zeros((N_SPLITS, y.shape[1]))
    for t in range(N_SPLITS):
        a_m, b_m = [], []
        for i, g in enumerate(groups):
            if g.size >= 2:
                a, b = _random_halves(g, rng)
                am, bm = y[a].mean(0), y[b].mean(0)
                if g.size >= 4:
                    half_sp[t, i] = _r_rows(am[None], bm[None])[0]
            else:
                am = bm = np.full(y.shape[1], np.nan)
            a_m.append(am); b_m.append(bm)
        half_px[t] = _r_cols(np.stack(a_m), np.stack(b_m))
    r_half_sp = np.nanmean(half_sp, 0)                               # (k,)
    rel_full_sp = np.array([reliability_of_mean(r, g.size // 2, g.size) for r, g in zip(r_half_sp, groups)])
    mean_map_ceil = np.where(n_k >= 4, _sqrt0(rel_full_sp), np.nan)
    pixel_stim_ceil = _sqrt0(reliability_of_mean(half_px.mean(0), 1, 2))   # Spearman-Brown, halves -> full

    # ---- ceiling: trial spatial r, LOO stimulus mean corrected for its own noise
    trial_ceil = np.full(n, np.nan)
    for i, g in enumerate(groups):
        if g.size < 4 or not np.isfinite(r_half_sp[i]):
            continue
        tot = y[g].sum(0)
        loo = (tot[None] - y[g]) / (g.size - 1)
        rel = reliability_of_mean(r_half_sp[i], g.size // 2, g.size - 1)
        raw = _r_rows(y[g], loo)
        trial_ceil[g] = np.where(rel > 0, raw / np.sqrt(np.clip(rel, 1e-12, None)), 0.0)
    trial_ceil = np.clip(trial_ceil, None, 1.0)

    per = pd.DataFrame(dict(stimulus=ids, n_trials=n_k.astype(int),
                            trial_r=[np.nanmean(trial_r[g]) for g in groups],
                            trial_r_ceiling=[np.nanmean(trial_ceil[g]) if np.isfinite(trial_ceil[g]).any() else np.nan
                                             for g in groups],
                            mean_map_r=mean_map, mean_map_r_ceiling=mean_map_ceil,
                            split_half_spatial_r=r_half_sp))
    summary = dict(
        n_stimuli=k, n_test_trials=int(n), n_pixels=int(y.shape[1]),
        pixel_r_trials=float(np.nanmean(pixel_trials)), pixel_r_trials_ceiling=float(np.nanmean(pixel_trials_ceil)),
        trial_r=float(np.nanmean(trial_r)), trial_r_ceiling=float(np.nanmean(trial_ceil)),
        mean_map_r=float(np.nanmean(mean_map)), mean_map_r_ceiling=float(np.nanmean(mean_map_ceil)),
        pixel_r_stimuli=float(np.nanmean(pixel_stim)), pixel_r_stimuli_ceiling=float(np.nanmean(pixel_stim_ceil)),
        pixel_r_stimuli_split_half=float(np.nanmean(half_px)),   # comparable to the old report's "noise ceiling"
    )
    for key, _ in METRICS:
        c = summary[f"{key}_ceiling"]
        summary[f"{key}_over_ceiling"] = summary[key] / c if np.isfinite(c) and c > 0 else np.nan
    pixels = dict(pixel_r_trials=pixel_trials, pixel_r_trials_ceiling=pixel_trials_ceil,
                  pixel_r_stimuli=pixel_stim, pixel_r_stimuli_ceiling=pixel_stim_ceil)
    means = dict(names=np.array(ids), obs_mean=obs_m.astype(np.float32), pred_mean=pred_m.astype(np.float32))
    return dict(summary=summary, per_stimulus=per, pixels=pixels, means=means)
