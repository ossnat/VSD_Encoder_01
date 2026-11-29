"""Global channel ridge: one weight per warped CNN channel (shared over pixels).

After Schira+affine pull-warp, each trial is ``X (C, H, W)``. Fit::

    Y_ij ≈ Σ_c w_c · X_{c,ij} + b

with the same ``(w, b)`` at every valid pixel. Spatial structure comes only
from the geometry warp; the learned part is filter gains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

from src.schira_encoding.arrays import as_feature_batch, as_target_maps

# How the ridge penalty is chosen (config ``global_channel_ridge.alpha_selection``):
#   "val_stimuli": hold out a fraction of the training stimuli, pick the alpha with the best mean trial spatial r on
#                  them, then refit on all training trials with that alpha (default).
#   "gcv":         sklearn RidgeCV leave-one-sample-out; samples are (trial, pixel) so it is optimistic (old behaviour).
ALPHA_SELECTION_MODES = ("val_stimuli", "gcv")


@dataclass
class GlobalChannelRidgeResult:
    """Shared channel weights on Schira-warped CNN maps."""

    weights: np.ndarray  # (C,)
    intercept: float
    alpha: float
    valid: np.ndarray  # (H, W) bool — pixels used in the design matrix
    spatial_size: tuple[int, int]
    n_channels: int
    standardize_features: bool
    feature_mean: np.ndarray | None  # (C,) when standardized
    feature_scale: np.ndarray | None  # (C,)
    n_samples: int


def fit_global_channel_ridge(
    x: np.ndarray,
    y: np.ndarray,
    *,
    valid: np.ndarray,
    alphas: np.ndarray | list[float],
    standardize_features: bool = True,
    min_samples: int = 64,
) -> GlobalChannelRidgeResult:
    """Fit one ridge over all (trial, valid-pixel) samples.

    Feature standardization (option B): per-channel mean/std over the stacked
    train samples (trials × masked pixels), fit on train only.
    """
    x_arr = np.asarray(x)
    if x_arr.ndim != 4:
        raise ValueError(f"Expected X (n, C, H, W), got {x_arr.shape}")
    n_trials, n_channels, height, width = x_arr.shape
    spatial_size = (height, width)
    x_arr = as_feature_batch(x_arr, spatial_size)
    y_arr = as_target_maps(y, spatial_size)
    if y_arr.shape[0] != n_trials:
        raise ValueError(f"X/Y trial count mismatch: {n_trials} vs {y_arr.shape[0]}")

    mask = np.asarray(valid, dtype=bool)
    if mask.shape != (height, width):
        raise ValueError(f"valid shape {mask.shape} != {(height, width)}")
    if not mask.any():
        raise ValueError("valid mask has no True pixels")

    alpha_grid = np.asarray(alphas, dtype=np.float64).ravel()
    if alpha_grid.size == 0:
        raise ValueError("alphas must be non-empty")

    # Stack (trial, pixel) → design matrix (n_samples, C).
    x_pix = x_arr[:, :, mask].transpose(0, 2, 1).reshape(-1, n_channels)
    y_pix = y_arr[:, mask].reshape(-1)
    finite = np.isfinite(y_pix) & np.isfinite(x_pix).all(axis=1)
    x_pix = x_pix[finite]
    y_pix = y_pix[finite]
    n_samples = int(x_pix.shape[0])
    if n_samples < min_samples:
        raise ValueError(
            f"Need at least {min_samples} finite (trial,pixel) samples, got {n_samples}"
        )

    feat_mean: np.ndarray | None = None
    feat_scale: np.ndarray | None = None
    x_fit = x_pix
    if standardize_features:
        feat_mean = np.mean(x_pix, axis=0)
        feat_scale = np.std(x_pix, axis=0)
        feat_scale = np.where(feat_scale < 1e-8, 1.0, feat_scale)
        x_fit = (x_pix - feat_mean) / feat_scale

    if alpha_grid.size > 1:
        model = RidgeCV(alphas=alpha_grid, cv=None, fit_intercept=True)
        model.fit(x_fit, y_pix)
        alpha = float(np.asarray(model.alpha_).reshape(-1)[0])
    else:
        model = Ridge(alpha=float(alpha_grid[0]), fit_intercept=True)
        model.fit(x_fit, y_pix)
        alpha = float(alpha_grid[0])

    return GlobalChannelRidgeResult(
        weights=np.asarray(model.coef_, dtype=np.float32).ravel(),
        intercept=float(model.intercept_),
        alpha=alpha,
        valid=mask,
        spatial_size=spatial_size,
        n_channels=n_channels,
        standardize_features=standardize_features,
        feature_mean=None if feat_mean is None else feat_mean.astype(np.float32),
        feature_scale=None if feat_scale is None else feat_scale.astype(np.float32),
        n_samples=n_samples,
    )


def predict_global_channel_ridge(
    x: np.ndarray,
    result: GlobalChannelRidgeResult,
    *,
    fill: float = np.nan,
) -> np.ndarray:
    """Predict maps ``(n, H, W)`` from warped features ``(n, C, H, W)``."""
    x_arr = as_feature_batch(x, result.spatial_size)
    n_trials, n_channels, height, width = x_arr.shape
    if n_channels != result.n_channels:
        raise ValueError(
            f"Channel mismatch: X has {n_channels}, model has {result.n_channels}"
        )

    if result.standardize_features:
        if result.feature_mean is None or result.feature_scale is None:
            raise ValueError("Missing feature_mean/scale for standardized model")
        mean = result.feature_mean.astype(np.float64).reshape(1, n_channels, 1, 1)
        scale = result.feature_scale.astype(np.float64).reshape(1, n_channels, 1, 1)
        x_use = (x_arr - mean) / scale
    else:
        x_use = x_arr

    w = result.weights.astype(np.float64).reshape(1, n_channels, 1, 1)
    pred = (x_use * w).sum(axis=1) + float(result.intercept)
    out = np.full((n_trials, height, width), fill, dtype=np.float32)
    out[:, result.valid] = pred[:, result.valid].astype(np.float32)
    return out


def stimulus_val_rows(stimulus_ids, *, val_fraction: float = 0.2, seed: int = 17) -> np.ndarray:
    """Boolean rows of a held-out set of whole stimuli (every trial of a chosen stimulus goes to val)."""
    ids = np.asarray(stimulus_ids).astype(str)
    uniq = np.unique(ids)
    if uniq.size < 2:
        raise ValueError("need at least 2 stimuli to hold some out for alpha selection")
    n_val = min(uniq.size - 1, max(1, int(round(uniq.size * val_fraction))))
    val_ids = np.random.default_rng(seed).choice(uniq, size=n_val, replace=False)
    return np.isin(ids, val_ids)


def _design(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, c = x.shape[:2]
    x_pix = x[:, :, mask].transpose(0, 2, 1).reshape(-1, c).astype(np.float64)
    return x_pix, y[:, mask].reshape(-1).astype(np.float64)


def select_alpha_on_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    valid: np.ndarray,
    alphas: np.ndarray | list[float],
    standardize_features: bool = True,
) -> tuple[float, dict[float, float]]:
    """Fit on ``train`` for every alpha, score on ``val`` by mean trial spatial r inside ``valid``.

    Ridge in closed form on centred data: the 64x64 Gram matrix is built once, so the whole grid costs about one fit.
    Returns the best alpha and {alpha: mean val r}.
    """
    mask = np.asarray(valid, dtype=bool)
    x_tr, y_tr = _design(np.asarray(x_train), np.asarray(y_train), mask)
    ok = np.isfinite(y_tr) & np.isfinite(x_tr).all(axis=1)
    x_tr, y_tr = x_tr[ok], y_tr[ok]
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0) if standardize_features else np.ones_like(mu)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (x_tr - mu) / sd
    zm = z.mean(axis=0)                                   # 0 when standardized; kept general
    zc = z - zm
    gram = zc.T @ zc
    rhs = zc.T @ (y_tr - y_tr.mean())

    x_va = np.asarray(x_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.float64)
    z_va = (x_va[:, :, mask] - mu[None, :, None]) / sd[None, :, None]       # (n, C, P)
    yv = y_va[:, mask]                                                       # (n, P)
    scores: dict[float, float] = {}
    for a in np.asarray(alphas, dtype=np.float64).ravel():
        w = np.linalg.solve(gram + a * np.eye(gram.shape[0]), rhs)
        pred = np.einsum("ncp,c->np", z_va, w)          # intercept does not change spatial r
        rs = []
        for p_i, y_i in zip(pred, yv):
            f = np.isfinite(p_i) & np.isfinite(y_i)
            if f.sum() > 2 and p_i[f].std() > 1e-12 and y_i[f].std() > 1e-12:
                rs.append(np.corrcoef(p_i[f], y_i[f])[0, 1])
        scores[float(a)] = float(np.mean(rs)) if rs else float("nan")
    finite = {a: r for a, r in scores.items() if np.isfinite(r)}
    if not finite:
        raise ValueError("no finite validation score for any alpha")
    return max(finite, key=finite.get), scores


def fit_with_alpha_selection(
    x: np.ndarray,
    y: np.ndarray,
    stimulus_ids,
    *,
    valid: np.ndarray,
    alphas: np.ndarray | list[float],
    standardize_features: bool = True,
    mode: str = "val_stimuli",
    val_fraction: float = 0.2,
    seed: int = 17,
) -> tuple[GlobalChannelRidgeResult, dict]:
    """Choose alpha (see ``ALPHA_SELECTION_MODES``), then fit on all of ``x, y`` with it.

    Returns the model and a dict describing the selection (mode, held-out stimuli, score per alpha).
    """
    if mode not in ALPHA_SELECTION_MODES:
        raise ValueError(f"alpha_selection must be one of {ALPHA_SELECTION_MODES}, got {mode!r}")
    if mode == "gcv":
        res = fit_global_channel_ridge(x, y, valid=valid, alphas=alphas, standardize_features=standardize_features)
        return res, {"alpha_selection": "gcv"}
    ids = np.asarray(stimulus_ids).astype(str)
    is_val = stimulus_val_rows(ids, val_fraction=val_fraction, seed=seed)
    best, scores = select_alpha_on_validation(
        x[~is_val], y[~is_val], x[is_val], y[is_val],
        valid=valid, alphas=alphas, standardize_features=standardize_features,
    )
    res = fit_global_channel_ridge(x, y, valid=valid, alphas=[best], standardize_features=standardize_features)
    info = {
        "alpha_selection": "val_stimuli",
        "alpha_val_stimuli": sorted(str(s) for s in set(ids[is_val])),
        "alpha_val_n_trials": int(is_val.sum()),
        "alpha_val_r": {f"{a:g}": r for a, r in scores.items()},
    }
    return res, info
