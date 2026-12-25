"""Ridge readouts for the readout comparison (script 35), with the penalty chosen on held-out stimuli.

Every readout here picks its ridge penalty on validation stimuli (all trials of ~20% of the training stimuli,
``global_channel_model.stimulus_val_rows``), then refits on all training trials with the chosen penalty. The global
channel ridge (``global_channel_model``) uses the same rule: one penalty, chosen by mean trial spatial r.

* **local** (Schira + CNN, V·C weights): at each camera pixel, ridge on the C Schira-warped channel values there.
  Penalty per pixel, by MSE.
* **flattened** (ridge over CNN, V·H·W·C weights): at each camera pixel, ridge on all H·W·C raw CNN feature values.
  Solved in the dual (kernel) form, so the P × H·W·C weight matrix is never built; the predictions are identical.
  Penalty per pixel, by MSE.
* **schira_residual** (two stages, C + V·H·W·C weights): the global channel model, then the flattened ridge on what it
  leaves unexplained, ``y_v = Σ_c w_c x_cv + b + (F · u_v + d_v)``. Because the first stage is itself linear in the raw
  features, this is the flattened ridge with its weights shrunk towards the Schira weights instead of towards zero.
  The second penalty is per pixel by MSE, on residuals of a first stage fitted without the validation stimuli
  (``fit_flat(y_select=...)``), with "no correction" as one of the choices.
* **gain** (Schira + CNN + per-pixel gain, C + V weights): the global channel model times a gain at each pixel,
  ``y_v = g_v · Σ_c w_c x_cv + b_v``. Alternating least squares: ridge on the shared ``w`` with the gains fixed, then
  least squares for each ``g_v`` with ``w`` fixed (one number per pixel, no penalty); after each round the gains are
  rescaled to RMS 1 (and ``w`` by the inverse), so the penalty on ``w`` has a fixed meaning. Starts from ``g = 1``,
  i.e. from the global channel model. One penalty (on ``w``), chosen by mean trial spatial r, as in the global model.
* **factorized** (per-pixel channel weights × per-pixel spatial map, V·(H·W + C) weights): at each camera pixel, a
  channel vector ``a_v`` (C) and a spatial map ``m_v`` (H·W) on the raw CNN feature map,
  ``y_v = Σ_{c,s} a_vc m_vs F_cs + b_v`` (a rank-1 version of the flattened weights). Penalty
  ``λ_v (|a_v|² + |m_v|²)``; alternating ridge (``a_v`` with ``m_v`` fixed, then ``m_v`` with ``a_v`` fixed, in the dual
  form), rescaling ``a_v`` and ``m_v`` to equal norms after each round (this leaves the prediction unchanged and can
  only lower the penalty). Starts from a uniform spatial map (spatial mean of each channel). Penalty per pixel, by
  MSE, along a warm-started path from the largest to the smallest penalty.

Feature scaling (same idea as the global channel ridge): each feature is centred on its training-trial mean, and each
**channel** is divided by one s.d. computed over all training trials and all positions (local: the fit pixels;
flattened and factorized: the H·W feature-map positions). The gain readout centres and scales each channel exactly
as the global model does (one mean and one s.d. per channel over trials and fit pixels). Scaling each position separately would divide features that are almost
always zero in training (positions small stimuli never reach) by a tiny s.d., and a large test stimulus that switches
them on would then give predictions orders of magnitude off. Targets are centred per pixel (so every readout
here has a per-pixel intercept; the global channel model has a single one).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _channel_sd(centred: np.ndarray, channel_axis: int) -> np.ndarray:
    """One s.d. per channel over every other axis of already-centred features (constant channels get 1)."""
    xc = np.moveaxis(centred, channel_axis, 0)
    sd = np.array([np.sqrt(np.mean(np.square(ch, dtype=np.float64))) for ch in xc])   # one channel at a time
    return np.where(sd < 1e-8, 1.0, sd)


# ------------------------------------------------------------------------------------------------ local (V·C)
@dataclass
class LocalReadout:
    weights: np.ndarray      # (P, C) on standardized features
    intercept: np.ndarray    # (P,)
    mu: np.ndarray           # (P, C) per-pixel training mean
    sd: np.ndarray           # (C,) per-channel s.d. over training trials and fit pixels
    alpha: np.ndarray        # (P,)


def _local_solve(xs: np.ndarray, yc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Ridge weights for every alpha, batched over pixels. xs (B, n, C), yc (B, n) -> (A, B, C)."""
    u, s, vt = np.linalg.svd(xs, full_matrices=False)               # (B,n,k) (B,k) (B,k,C)
    uty = np.einsum("bnk,bn->bk", u, yc)
    out = []
    for a in alphas:
        d = s / (s ** 2 + a)
        out.append(np.einsum("bkc,bk->bc", vt, d * uty))
    return np.stack(out)


def fit_local(x: np.ndarray, y: np.ndarray, val_rows: np.ndarray, alphas, *, chunk: int = 128) -> LocalReadout:
    """x (n, C, P) warped channel values at the P pixels, y (n, P) targets; val_rows (n,) bool."""
    alphas = np.asarray(alphas, np.float64)
    n, c, p = x.shape
    w_out = np.zeros((p, c)); b_out = np.zeros(p); mu_out = np.zeros((p, c)); a_out = np.zeros(p)
    fit_rows = ~val_rows
    sd_fit = _channel_sd(x[fit_rows] - x[fit_rows].mean(0, keepdims=True), 1)[None, None, :]   # (1,1,C)
    sd_all = _channel_sd(x - x.mean(0, keepdims=True), 1)[None, None, :]
    for lo in range(0, p, chunk):
        sl = slice(lo, min(lo + chunk, p))
        xb = np.moveaxis(x[:, :, sl], 2, 0).astype(np.float64)       # (B, n, C)
        yb = y[:, sl].T.astype(np.float64)                            # (B, n)
        # 1) choose alpha: fit on fit_rows, score MSE on val_rows
        mu, sd = xb[:, fit_rows].mean(1, keepdims=True), sd_fit
        xs_f = (xb[:, fit_rows] - mu) / sd
        ym = yb[:, fit_rows].mean(1, keepdims=True)
        w = _local_solve(xs_f, yb[:, fit_rows] - ym, alphas)          # (A, B, C)
        xs_v = (xb[:, val_rows] - mu) / sd
        pred = np.einsum("bnc,abc->abn", xs_v, w) + ym[None]
        mse = ((pred - yb[None, :, val_rows]) ** 2).mean(-1)          # (A, B)
        best = alphas[np.argmin(mse, axis=0)]
        # 2) refit on all training rows with each pixel's alpha
        mu, sd = xb.mean(1, keepdims=True), sd_all
        xs = (xb - mu) / sd
        ym = yb.mean(1, keepdims=True)
        w_all = _local_solve(xs, yb - ym, alphas)                     # (A, B, C)
        pick = np.searchsorted(alphas, best) if np.all(np.diff(alphas) > 0) else \
            np.array([int(np.flatnonzero(alphas == a)[0]) for a in best])
        w_out[sl] = w_all[pick, np.arange(len(pick))]
        b_out[sl] = ym[:, 0]; mu_out[sl] = mu[:, 0]; a_out[sl] = best
    return LocalReadout(w_out, b_out, mu_out, sd_all[0, 0], a_out)


def tie_groups(rr: np.ndarray, cc: np.ndarray, k: int) -> np.ndarray:
    """Group id per fit pixel: its non-overlapping k×k block (grid aligned at (0, 0)). (P,) int."""
    _, g = np.unique(np.stack([rr // k, cc // k], 1), axis=0, return_inverse=True)
    return g.ravel()


def _tied_weights(xs: np.ndarray, yc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """One ridge over all pixels of a group: xs (g, n, C) standardized, yc (g, n) centred -> (A, C)."""
    gram = np.einsum("gnc,gnd->cd", xs, xs)
    lam, v = np.linalg.eigh(gram)
    vty = v.T @ np.einsum("gnc,gn->c", xs, yc)
    return np.stack([v @ (vty / (np.maximum(lam, 0) + a)) for a in alphas])


def fit_local_tied(x: np.ndarray, y: np.ndarray, val_rows: np.ndarray, alphas, groups: np.ndarray) -> LocalReadout:
    """Local readout whose channel weights are shared by the pixels of each group (``tie_groups``).

    Each pixel keeps its own features, its own centring (feature and target means) and so its own prediction; only
    the weight vector is shared, fitted on all the group's pixels together (its pixels' trials stacked as samples).
    Penalty per group, by MSE over the group's pixels on the validation rows. Same output as ``fit_local``.
    """
    alphas = np.asarray(alphas, np.float64)
    n, c, p = x.shape
    w_out = np.zeros((p, c)); b_out = np.zeros(p); mu_out = np.zeros((p, c)); a_out = np.zeros(p)
    fit_rows = ~val_rows
    sd_fit = _channel_sd(x[fit_rows] - x[fit_rows].mean(0, keepdims=True), 1)[None, None, :]
    sd_all = _channel_sd(x - x.mean(0, keepdims=True), 1)[None, None, :]
    for gid in np.unique(groups):
        px = np.flatnonzero(groups == gid)
        xb = np.moveaxis(x[:, :, px], 2, 0).astype(np.float64)       # (g, n, C)
        yb = y[:, px].T.astype(np.float64)                            # (g, n)
        mu = xb[:, fit_rows].mean(1, keepdims=True)
        ym = yb[:, fit_rows].mean(1, keepdims=True)
        w = _tied_weights((xb[:, fit_rows] - mu) / sd_fit, yb[:, fit_rows] - ym, alphas)      # (A, C)
        pred = np.einsum("gnc,ac->agn", (xb[:, val_rows] - mu) / sd_fit, w) + ym[None]
        best = int(np.argmin(((pred - yb[None, :, val_rows]) ** 2).mean((1, 2))))
        mu = xb.mean(1, keepdims=True)
        ym = yb.mean(1, keepdims=True)
        w_all = _tied_weights((xb - mu) / sd_all, yb - ym, alphas[[best]])[0]
        w_out[px] = w_all; b_out[px] = ym[:, 0]; mu_out[px] = mu[:, 0]; a_out[px] = alphas[best]
    return LocalReadout(w_out, b_out, mu_out, sd_all[0, 0], a_out)


def predict_local(x: np.ndarray, m: LocalReadout) -> np.ndarray:
    """x (n, C, P) -> (n, P)."""
    xs = (np.moveaxis(x, 1, 2).astype(np.float64) - m.mu[None]) / m.sd[None, None]   # (n, P, C)
    return np.einsum("npc,pc->np", xs, m.weights) + m.intercept[None]


# ------------------------------------------------------------------------------------------------ flattened (V·H·W·C)
@dataclass
class FlatReadout:
    x_train: np.ndarray      # (n, F) standardized float32 training features
    dual: np.ndarray         # (n, P) dual coefficients, prediction = x_std @ x_train.T @ dual + intercept
    intercept: np.ndarray    # (P,)
    mu: np.ndarray           # (F,) per-feature training mean
    sd: np.ndarray           # (F,) per-channel s.d. (over trials and positions), repeated over the positions
    alpha: np.ndarray        # (P,)


def _standardize_flat(x: np.ndarray, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Centre each feature and divide each channel by one s.d., in place; x (n, F) float32, channel-major."""
    mu = x.mean(axis=0)
    x -= mu
    n = x.shape[0]
    sd_c = _channel_sd(x.reshape(n, n_channels, -1), 1)               # (C,)
    sd = np.repeat(sd_c, x.shape[1] // n_channels).astype(np.float32)
    x /= sd
    return mu, sd


def _gram(a: np.ndarray, b: np.ndarray, chunk: int = 50000) -> np.ndarray:
    """a @ b.T in float64, accumulated over feature chunks (a, b float32)."""
    out = np.zeros((a.shape[0], b.shape[0]))
    for lo in range(0, a.shape[1], chunk):
        out += a[:, lo:lo + chunk].astype(np.float64) @ b[:, lo:lo + chunk].astype(np.float64).T
    return out


def _dual_all_alphas(k: np.ndarray, yc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """(K + a I)^-1 yc for every alpha -> (A, n, P)."""
    s, u = np.linalg.eigh(k)
    s = np.clip(s, 0, None)
    uty = u.T @ yc
    return np.stack([u @ (uty / (s + a)[:, None]) for a in alphas])


def fit_flat(x: np.ndarray, y: np.ndarray, val_rows: np.ndarray, alphas, *, n_channels: int,
             y_select: np.ndarray | None = None, allow_zero: bool = False) -> FlatReadout:
    """x (n, F) float32 raw features, channel-major (F = C·H·W); y (n, P) targets; val_rows (n,) bool.
    ``x`` is scaled in place.

    ``y_select``: targets used only to choose the penalties (default ``y``). For a second stage fitted on the
    residuals of a first model, these are the residuals of the first model fitted WITHOUT the validation rows.
    ``allow_zero``: also offer "no weights" (alpha = inf: the prediction is the intercept) at each pixel."""
    alphas = np.asarray(alphas, np.float64)
    mu, sd = _standardize_flat(x, n_channels)
    k = _gram(x, x)
    y = y.astype(np.float64)
    ys = y if y_select is None else y_select.astype(np.float64)
    if allow_zero:
        alphas = np.append(alphas, np.inf)                            # 1 / (s + inf) = 0: zero weights
    fit_rows = ~val_rows
    # 1) choose alpha per pixel on the validation stimuli (features standardized on all training trials)
    ym = ys[fit_rows].mean(0)
    duals = _dual_all_alphas(k[np.ix_(fit_rows, fit_rows)], ys[fit_rows] - ym, alphas)
    k_vf = k[np.ix_(val_rows, fit_rows)]
    mse = np.stack([((k_vf @ d + ym - ys[val_rows]) ** 2).mean(0) for d in duals])   # (A, P)
    pick = np.argmin(mse, axis=0)
    # 2) refit on all training trials
    ym = y.mean(0)
    duals = _dual_all_alphas(k, y - ym, alphas)
    dual = duals[pick, :, np.arange(y.shape[1])].T                    # (n, P)
    return FlatReadout(x, dual, ym, mu, sd, alphas[pick])


def channel_ridge_residuals_without(x: np.ndarray, y: np.ndarray, groups: np.ndarray, model) -> dict:
    """Per training stimulus: the residuals of the global channel ridge refitted WITHOUT that stimulus, on all trials.

    x (n, C, 1, P), y (n, P); ``model``: the fitted global ridge, whose penalty and feature scaling are kept.
    Uses per-stimulus sums, so the refits cost almost nothing. -> {stimulus: (n, P) float32}"""
    n, c, _, p = x.shape
    mu = np.zeros(c) if model.feature_mean is None else np.asarray(model.feature_mean, np.float64)
    sd = np.ones(c) if model.feature_scale is None else np.asarray(model.feature_scale, np.float64)
    design = lambda rows: ((x[rows, :, 0].transpose(0, 2, 1) - mu) / sd).reshape(-1, c)
    chunks = [(g, rows) for g in np.unique(groups)
              for rows in np.array_split(np.flatnonzero(groups == g), max(1, int(np.ceil((groups == g).sum() / 50))))]
    names = list(np.unique(groups))
    sums = {g: [0.0, 0.0, 0.0, 0.0, 0.0] for g in names}
    for g, rows in chunks:
        d, v = design(rows), y[rows].ravel().astype(np.float64)
        for i, add in enumerate((len(v), d.sum(0), d.T @ d, v.sum(), d.T @ v)):
            sums[g][i] = sums[g][i] + add
    w, b = [], []
    for g in names:
        m, sx, xx, sy, xy = (sum(sums[q][i] for q in names if q != g) for i in range(5))
        w.append(np.linalg.solve(xx - np.outer(sx, sx) / m + float(model.alpha) * np.eye(c), xy - sx * sy / m))
        b.append((sy - sx @ w[-1]) / m)
    out = {g: np.empty((n, p), np.float32) for g in names}
    for _, rows in chunks:
        pred = design(rows) @ np.stack(w, 1) + np.asarray(b)
        for i, g in enumerate(names):
            out[g][rows] = y[rows] - pred[:, i].reshape(len(rows), p)
    return out


def fit_flat_shared(x: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas, *, n_channels: int,
                    y_without: dict | None = None, score_pixels: np.ndarray | None = None) -> FlatReadout:
    """``fit_flat`` with ONE penalty for all pixels, chosen by leaving out each training stimulus in turn.

    Error of a penalty: MSE over the left-out stimulus' trials and all pixels, averaged over stimuli (equal weight);
    "no weights" (alpha = inf) is one of the choices. ``y_without``: for a second stage, the targets to use when a
    stimulus is left out (``channel_ridge_residuals_without``). ``score_pixels`` (P,) bool: pixels counted in the error
    (default all). ``x`` is scaled in place."""
    px = np.ones(y.shape[1], bool) if score_pixels is None else np.asarray(score_pixels, bool)
    alphas = np.append(np.asarray(alphas, np.float64), np.inf)
    mu, sd = _standardize_flat(x, n_channels)
    k, y = _gram(x, x), y.astype(np.float64)
    names = np.unique(groups)
    err = np.zeros(len(alphas))
    for g in names:
        ys = y if y_without is None else y_without[g].astype(np.float64)
        v, f = groups == g, groups != g
        ym = ys[f].mean(0)
        kf, kv = k[np.ix_(f, f)], k[np.ix_(v, f)]                     # features re-centred without the left-out stimulus
        col = kf.mean(0)
        kv = kv - col - kv.mean(1, keepdims=True) + col.mean()
        kf = kf - col - col[:, None] + col.mean()
        s, u = np.linalg.eigh(kf)
        proj, uty = kv @ u, u.T @ (ys[f] - ym)
        for i, a in enumerate(alphas):
            err[i] += ((proj @ (uty / (np.clip(s, 0, None) + a)[:, None]) + ym - ys[v])[:, px] ** 2).mean() / len(names)
    best = alphas[int(np.argmin(err))]
    ym = y.mean(0)
    return FlatReadout(x, _dual_all_alphas(k, y - ym, np.array([best]))[0], ym, mu, sd, np.full(y.shape[1], best))


def predict_flat(x: np.ndarray, m: FlatReadout) -> np.ndarray:
    xs = ((x - m.mu) / m.sd).astype(np.float32)
    return _gram(xs, m.x_train) @ m.dual + m.intercept[None]


def _row_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r between matching rows of a and b (n, P) -> (n,)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.where(den > 1e-12, (a * b).sum(1) / np.where(den > 1e-12, den, 1.0), np.nan)


# ------------------------------------------------------------------------------------------------ gain (C + V)
@dataclass
class GainReadout:
    w: np.ndarray            # (C,) shared channel weights on standardized features
    gain: np.ndarray         # (P,) per-pixel gain (RMS 1)
    intercept: np.ndarray    # (P,)
    mu: np.ndarray           # (C,) per-channel mean over training trials and fit pixels
    sd: np.ndarray           # (C,) per-channel s.d. over training trials and fit pixels
    alpha: float
    val_r: dict              # {alpha: mean validation trial spatial r}


def _gain_als(xs: np.ndarray, yc: np.ndarray, lam: float, g: np.ndarray, *, n_iter: int, tol: float,
              chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Alternating fit of y_c ≈ g_v · (xs_v · w). xs (n, C, P) standardized, yc (n, P) centred, g (P,) start."""
    n, c, _ = xs.shape
    eye = np.eye(c)
    w = np.zeros(c)
    for _ in range(n_iter):
        a_mat, b_vec = np.zeros((c, c)), np.zeros(c)
        for lo in range(0, n, chunk):
            xg = xs[lo:lo + chunk] * g[None, None, :]                    # (b, C, P)
            a_mat += np.tensordot(xg, xg, axes=([0, 2], [0, 2]))
            b_vec += np.tensordot(xg, yc[lo:lo + chunk], axes=([0, 2], [0, 1]))
        w = np.linalg.solve(a_mat + lam * eye, b_vec)
        z = np.tensordot(xs, w, axes=([1], [0]))                         # (n, P)
        zz = (z * z).sum(0)
        g_new = (z * yc).sum(0) / np.where(zz > 0, zz, 1.0)          # scale-free, also when w is tiny
        s = np.sqrt(np.mean(g_new ** 2))
        s = s if g_new.mean() >= 0 else -s
        if abs(s) < 1e-12:
            break
        g_new, w = g_new / s, w * s                                      # same prediction, RMS gain 1
        done = np.max(np.abs(g_new - g)) < tol
        g = g_new
        if done:
            break
    return w, g


def fit_gain(x: np.ndarray, y: np.ndarray, val_rows: np.ndarray, alphas, *, n_iter: int = 20,
             tol: float = 1e-4) -> GainReadout:
    """x (n, C, P) warped channel values at the P pixels, y (n, P) targets; val_rows (n,) bool.

    For every penalty (largest first, each warm-started from the previous gains) fit on the non-validation rows and
    score the mean trial spatial r on the validation rows; refit on all rows with the best penalty, starting from its
    gains."""
    alphas = np.sort(np.asarray(alphas, np.float64))[::-1]
    n, c, p = x.shape
    mu = np.array([x[:, j].mean(dtype=np.float64) for j in range(c)])
    xs = (x - mu[None, :, None]).astype(np.float32)
    sd = _channel_sd(xs, 1)
    xs /= sd[None, :, None].astype(np.float32)
    y = y.astype(np.float64)
    fit_rows = ~val_rows
    x_f, x_v = xs[fit_rows], xs[val_rows]
    ym = y[fit_rows].mean(0)
    yc_f = y[fit_rows] - ym
    g = np.ones(p)
    val_r, gains = {}, {}
    for a in alphas:
        w, g = _gain_als(x_f, yc_f, a, g, n_iter=n_iter, tol=tol)
        pred = g[None] * np.tensordot(x_v, w, axes=([1], [0])) + ym[None]
        val_r[float(a)] = float(np.nanmean(_row_r(pred, y[val_rows])))
        gains[float(a)] = g.copy()
    del x_f, x_v
    best = max(val_r, key=lambda k: -np.inf if not np.isfinite(val_r[k]) else val_r[k])
    ym = y.mean(0)
    w, g = _gain_als(xs, y - ym, best, gains[best], n_iter=n_iter, tol=tol)
    return GainReadout(w, g, ym, mu, sd, best, val_r)


def predict_gain(x: np.ndarray, m: GainReadout) -> np.ndarray:
    """x (n, C, P) -> (n, P)."""
    xs = (x - m.mu[None, :, None]) / m.sd[None, :, None]
    return m.gain[None] * np.tensordot(xs, m.w, axes=([1], [0])) + m.intercept[None]


# ------------------------------------------------------------------------------------------------ factorized V·(H·W + C)
# Layout: standardized features as xc (C, n, S), so every step is one large multi-core matrix product.
@dataclass
class FactorizedReadout:
    a: np.ndarray            # (P, C) per-pixel channel weights
    m: np.ndarray            # (P, S) per-pixel spatial map over the S = H·W feature-map positions
    intercept: np.ndarray    # (P,)
    mu: np.ndarray           # (F,) per-feature training mean (channel-major F = C·S)
    sd: np.ndarray           # (F,) per-channel s.d., repeated over the positions
    alpha: np.ndarray        # (P,)


def _to_cns(x: np.ndarray, n_channels: int) -> np.ndarray:
    """(n, F) channel-major -> contiguous (C, n, S) float32."""
    n = x.shape[0]
    return np.ascontiguousarray(x.reshape(n, n_channels, -1).transpose(1, 0, 2), dtype=np.float32)


def _fact_z(xc: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Channel-weighted maps Σ_c a_bc X_c -> (B, n, S)."""
    c, n, s = xc.shape
    return (a.astype(np.float32) @ xc.reshape(c, n * s)).reshape(-1, n, s)


def _fact_a_step(xc: np.ndarray, m: np.ndarray, yc: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Channel weights given spatial maps. xc (C, n, S), m (B, S), yc (n, B), lam (B,) -> a (B, C)."""
    c, n, s = xc.shape
    u = (xc.reshape(c * n, s) @ m.T.astype(np.float32)).reshape(c, n, -1)
    u = np.ascontiguousarray(u.transpose(2, 1, 0), dtype=np.float64)                     # (B, n, C)
    lhs = np.matmul(u.transpose(0, 2, 1), u) + lam[:, None, None] * np.eye(c)[None]
    rhs = np.matmul(u.transpose(0, 2, 1), yc.T[..., None])                               # (B, C, 1)
    return np.linalg.solve(lhs, rhs)[..., 0]


def _fact_m_step(xc: np.ndarray, a: np.ndarray, yc: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Spatial maps given channel weights, in the dual form (n < S), Cholesky per pixel. -> m (B, S)."""
    from scipy.linalg import cho_solve
    z = _fact_z(xc, a)                                                                   # (B, n, S)
    n = z.shape[1]
    k = np.matmul(z, z.transpose(0, 2, 1)).astype(np.float64)                            # (B, n, n)
    diag = k[:, np.arange(n), np.arange(n)]
    # + 1e-6 x mean diagonal: the float32 kernel can be indefinite at that level when the penalty is tiny
    k[:, np.arange(n), np.arange(n)] += lam[:, None] + 1e-6 * diag.mean(1, keepdims=True)
    try:
        chol = np.linalg.cholesky(k)
        dual = np.stack([cho_solve((chol[b], True), yc[:, b]) for b in range(len(lam))])  # (B, n)
    except np.linalg.LinAlgError:
        dual = np.linalg.solve(k, yc.T[..., None])[..., 0]
    return np.matmul(dual[:, None, :].astype(np.float32), z)[:, 0, :].astype(np.float64)


def _fact_balance(a: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    na, nm = np.linalg.norm(a, axis=1), np.linalg.norm(m, axis=1)
    f = np.sqrt(np.where(na > 1e-12, nm / np.where(na > 1e-12, na, 1.0), 1.0))
    return a * f[:, None], m / np.where(f > 1e-12, f, 1.0)[:, None]


def _unit_rows(m: np.ndarray) -> np.ndarray:
    """Rows scaled to unit norm; all-zero rows replaced by the uniform map."""
    nm = np.linalg.norm(m, axis=1, keepdims=True)
    uni = np.full_like(m, 1.0 / np.sqrt(m.shape[1]))
    return np.where(nm > 1e-12, m / np.where(nm > 1e-12, nm, 1.0), uni)


def _fact_als(xc, yc, m, lam, n_iter):
    """n_iter rounds of (a-step, m-step, balance), starting from the direction of the maps m. Returns a, m."""
    m = _unit_rows(m)
    a = None
    for _ in range(n_iter):
        a = _fact_a_step(xc, m, yc, lam)
        m = _fact_m_step(xc, a, yc, lam)
        a, m = _fact_balance(a, m)
    return a, m


def _fact_predict(xc: np.ndarray, a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """xc (C, n, S) standardized, a (B, C), m (B, S) -> (n, B)."""
    z = _fact_z(xc, a)                                                                   # (B, n, S)
    return np.matmul(z, m.astype(np.float32)[..., None])[..., 0].T.astype(np.float64)


def fit_factorized(x: np.ndarray, y: np.ndarray, val_rows: np.ndarray, alphas, *, n_channels: int,
                   n_iter_path: int = 1, n_iter_refit: int = 2, chunk: int = 32,
                   scale_targets: bool = False) -> FactorizedReadout:
    """x (n, F) float32 raw features, channel-major (F = C·S); y (n, P) targets; val_rows (n,) bool.
    ``x`` is scaled in place (as ``fit_flat``; features standardized on all training trials).

    For each chunk of pixels: walk the penalties from largest to smallest, ``n_iter_path`` ALS rounds each, each
    penalty starting from the direction of the previous maps, fitting on the non-validation rows and keeping, per
    pixel, the penalty with the lowest validation MSE and its map; then refit on all rows with each pixel's penalty,
    ``n_iter_refit`` rounds from that map. Few rounds = an approximate alternating fit (chosen for run time).

    ``scale_targets``: divide the centred targets by their overall s.d. before fitting (and scale the channel weights
    back after). Unlike ridge, the penalty ``λ(|a|² + |m|²)`` acts like a penalty on the size of the weight product,
    not its square, so its effect depends on the units of y; raw ΔF/F (~1e-4) puts the useful penalties far below
    the shared grid. With unit-variance targets the grid means the same for every run."""
    alphas = np.sort(np.asarray(alphas, np.float64))[::-1]
    n, f = x.shape
    s = f // n_channels
    mu, sd = _standardize_flat(x, n_channels)
    y = y.astype(np.float64)
    y_scale = 1.0
    if scale_targets:
        y_scale = float(np.std(y - y.mean(0))) or 1.0
        y = y / y_scale
    p = y.shape[1]
    fit_rows = ~val_rows
    xc_f, xc_v = _to_cns(x[fit_rows], n_channels), _to_cns(x[val_rows], n_channels)
    ym_f, ym = y[fit_rows].mean(0), y.mean(0)
    best_m_all, best_a_all = np.zeros((p, s)), np.zeros(p)
    for lo in range(0, p, chunk):                                     # 1) penalty path on the fit rows
        sl = slice(lo, min(lo + chunk, p))
        b = sl.stop - sl.start
        yc_f = y[fit_rows, sl] - ym_f[sl]
        m = np.full((b, s), 1.0 / np.sqrt(s))
        best_mse, best_m, best_a = np.full(b, np.inf), m.copy(), np.full(b, alphas[0])
        for lam in alphas:
            a, m = _fact_als(xc_f, yc_f, m, np.full(b, lam), n_iter_path)
            mse = ((_fact_predict(xc_v, a, m) + ym_f[sl] - y[val_rows, sl]) ** 2).mean(0)
            better = mse < best_mse
            best_mse[better], best_a[better], best_m[better] = mse[better], lam, m[better]
        best_m_all[sl], best_a_all[sl] = best_m, best_a
    del xc_f, xc_v
    xc = _to_cns(x, n_channels)
    a_out, m_out = np.zeros((p, n_channels)), np.zeros((p, s))
    for lo in range(0, p, chunk):                                     # 2) refit on all training rows
        sl = slice(lo, min(lo + chunk, p))
        a, m = _fact_als(xc, y[:, sl] - ym[sl], best_m_all[sl], best_a_all[sl], n_iter_refit)
        a_out[sl], m_out[sl] = a, m
    return FactorizedReadout(a_out * y_scale, m_out, ym * y_scale, mu, sd, best_a_all)


def predict_factorized(x: np.ndarray, m: FactorizedReadout, *, chunk: int = 64) -> np.ndarray:
    """x (n, F) raw features -> (n, P)."""
    c = m.a.shape[1]
    xc = _to_cns(((x - m.mu) / m.sd).astype(np.float32), c)
    out = np.concatenate([_fact_predict(xc, m.a[lo:lo + chunk], m.m[lo:lo + chunk])
                          for lo in range(0, m.a.shape[0], chunk)], axis=1)
    return out + m.intercept[None]
