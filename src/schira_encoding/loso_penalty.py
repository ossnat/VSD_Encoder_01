"""One penalty rule for every model of the comparison (script 35, ``--penalty shared-loso``).

  * one penalty for the whole model (all pixels), from the same grid;
  * chosen by leaving out each TRAINING stimulus in turn (all contrasts / sessions of it);
  * error = MSE over the left-out stimulus' trials and the V1 fit pixels, averaged over stimuli with equal weight;
  * errors are of the prediction as it is scored: average training map + what the model adds for the image, both
    without the left-out stimulus.

The full linear map follows it in ``readouts.fit_flat_shared``; this module covers the Schira models (C+1, pixel-wise,
gain). Trials of one session and condition share one image, so features repeat: everything is computed on one row per
session x condition weighted by its trial count, which gives exactly the same fits and the same choice (the noise within a row adds
the same constant to every penalty's error).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .readouts import GainReadout, LocalReadout


@dataclass
class Rows:
    x: np.ndarray        # (U, C, P) features, one row per session x condition
    y: np.ndarray        # (U, P) mean target
    n: np.ndarray        # (U,) trials
    group: np.ndarray    # (U,) stimulus


def collapse(x: np.ndarray, y: np.ndarray, groups, keys) -> Rows:
    """x (n, C, P), y (n, P); ``keys``: session x condition per trial."""
    keys, groups = np.asarray(keys), np.asarray(groups)
    u, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    for i, k in enumerate(inv):
        if groups[i] != groups[first[k]] or not np.array_equal(x[i], x[first[k]]):
            raise ValueError(f"rows of {u[k]} differ in stimulus or features")
    n = np.bincount(inv).astype(float)
    ym = np.stack([y[inv == k].mean(0, dtype=np.float64) for k in range(len(u))])
    return Rows(x[first].astype(np.float64), ym, n, groups[first])


def _wmean(a, n):
    return np.tensordot(n, a, axes=1) / n.sum()


def _channel_scale(d: Rows, centre: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.einsum("u,ucp->c", d.n, (d.x - centre) ** 2) / (d.n.sum() * d.x.shape[2]))
    return np.where(sd < 1e-8, 1.0, sd)


def _score(d: Rows, v, f, added) -> np.ndarray:
    """added (U, P, A): what the model adds per row, before centring -> error per penalty."""
    e = d.y[v] - _wmean(d.y[f], d.n[f])
    p = added[v] - _wmean(added[f], d.n[f])
    return np.tensordot(d.n[v], ((e[:, :, None] - p) ** 2).mean(1), axes=1) / d.n[v].sum()


# ---------------------------------------------------------------------------------------------------- C+1
def choose_global(d: Rows, alphas) -> tuple[float, np.ndarray]:
    alphas = np.asarray(alphas, float)
    mu = np.einsum("u,ucp->c", d.n, d.x) / (d.n.sum() * d.x.shape[2])
    xs = (d.x - mu[None, :, None]) / _channel_scale(d, mu[None, :, None])[None, :, None]
    p, names, sums = d.x.shape[2], np.unique(d.group), {}
    for g in names:
        k = d.group == g
        xk = xs[k].transpose(1, 0, 2); xw = (xk * d.n[k][None, :, None]).reshape(len(mu), -1); xk = xk.reshape(len(mu), -1)
        sums[g] = [d.n[k].sum() * p, xw.sum(1), xw @ xk.T, d.n[k] @ d.y[k].sum(1), xw @ d.y[k].ravel()]
    err = np.zeros(len(alphas))
    for g in names:
        m, sx, xx, sy, xy = (sum(sums[q][i] for q in names if q != g) for i in range(5))
        s, q = np.linalg.eigh(xx - np.outer(sx, sx) / m)
        w = q @ ((q.T @ (xy - sx * sy / m))[:, None] / (np.clip(s, 0, None)[:, None] + alphas))
        err += _score(d, d.group == g, d.group != g, np.tensordot(xs, w, axes=([1], [0]))) / len(names)
    return float(alphas[np.argmin(err)]), err


# ---------------------------------------------------------------------------------------------------- pixel-wise
def _dual(xc, yc, n, alphas):
    """Weighted ridge per pixel, xc (B, U, C) and yc (B, U) centred -> weights (A, B, C)."""
    r = np.sqrt(n); xr = xc * r[None, :, None]
    s, q = np.linalg.eigh(xr @ xr.transpose(0, 2, 1))
    t = np.einsum("bku,bu->bk", q.transpose(0, 2, 1), yc * r)
    return np.stack([np.einsum("buc,bu->bc", xr, np.einsum("buk,bk->bu", q, t / (np.clip(s, 0, None) + a))) for a in alphas])


def fit_local_shared(d: Rows, alphas, *, chunk: int = 256) -> LocalReadout:
    alphas, names, p = np.asarray(alphas, float), np.unique(d.group), d.x.shape[2]
    centre = _wmean(d.x, d.n)
    sd = _channel_scale(d, centre[None])
    err = np.zeros(len(alphas))
    parts = [slice(lo, min(lo + chunk, p)) for lo in range(0, p, chunk)]
    xb = lambda sl: d.x[:, :, sl].transpose(2, 0, 1) / sd
    for sl in parts:
        x, y = xb(sl), d.y[:, sl].T
        for g in names:
            v, f = d.group == g, d.group != g
            mx, my = _wmean(x[:, f].transpose(1, 0, 2), d.n[f])[:, None], _wmean(y[:, f].T, d.n[f])[:, None]
            w = _dual(x[:, f] - mx, y[:, f] - my, d.n[f], alphas)
            e = (y[:, v] - my)[None] - np.einsum("bvc,abc->abv", x[:, v] - mx, w)
            err += ((e ** 2) @ d.n[v]).sum(1) / (d.n[v].sum() * p * len(names))
    best = float(alphas[np.argmin(err)])
    my = _wmean(d.y, d.n)
    w = np.concatenate([_dual(xb(sl) - (centre[:, sl].T / sd)[:, None], d.y[:, sl].T - my[sl, None], d.n, [best])[0] for sl in parts])
    return LocalReadout(w, my, centre.T, sd, np.full(p, best))


# ---------------------------------------------------------------------------------------------------- gain
def _moments(d: Rows, xp, k):
    """Per pixel, centred over rows k: xp (P, U, C) -> X'X (P, C, C), X'y (P, C)."""
    r = np.sqrt(d.n[k]); x = xp[:, k]
    x = (x - np.einsum("u,puc->pc", d.n[k], x)[:, None] / d.n[k].sum()) * r[None, :, None]
    y = ((d.y[k] - _wmean(d.y[k], d.n[k])) * r[:, None]).T
    return x.transpose(0, 2, 1) @ x, np.einsum("puc,pu->pc", x, y)


def _als(xx, xy, lam, g, n_iter, tol):
    c = xy.shape[1]; w = np.zeros(c); flat = xx.reshape(len(g), -1)
    for _ in range(n_iter):
        w = np.linalg.solve(((g ** 2) @ flat).reshape(c, c) + lam * np.eye(c), g @ xy)
        zz = (xx @ w) @ w
        new = (xy @ w) / np.where(zz > 0, zz, 1.0)
        s = np.sqrt(np.mean(new ** 2)) * (1 if new.mean() >= 0 else -1)
        if abs(s) < 1e-12:
            break
        new, w = new / s, w * s
        done = np.max(np.abs(new - g)) < tol
        g = new
        if done:
            break
    return w, g


def fit_gain_shared(d: Rows, alphas, *, n_iter: int = 20, tol: float = 1e-4) -> GainReadout:
    """y_v = g_v · Σ_c w_c x_cv + b_v with b_v free, so features are centred per pixel; scaled as in C+1."""
    alphas, names, p = np.sort(np.asarray(alphas, float))[::-1], np.unique(d.group), d.x.shape[2]
    mu = np.einsum("u,ucp->c", d.n, d.x) / (d.n.sum() * p)
    sd = _channel_scale(d, mu[None, :, None])
    xs = (d.x - mu[None, :, None]) / sd[None, :, None]
    xp = xs.transpose(2, 0, 1)
    err = np.zeros(len(alphas))
    for name in names:
        v, f = d.group == name, d.group != name
        xx, xy = _moments(d, xp, f)
        g, added = np.ones(p), []
        for a in alphas:                                              # largest first, warm-started
            w, g = _als(xx, xy, a, g, n_iter, tol)
            added.append(g * np.tensordot(xs, w, axes=([1], [0])))
        err += _score(d, v, f, np.stack(added, 2)) / len(names)
    best = int(np.argmin(err))
    xx, xy = _moments(d, xp, np.ones(len(d.n), bool))
    g = np.ones(p)
    for a in alphas[:best + 1]:
        w, g = _als(xx, xy, a, g, n_iter, tol)
    b = _wmean(d.y, d.n) - g * _wmean(np.tensordot(xs, w, axes=([1], [0])), d.n)
    return GainReadout(w, g, b, mu, sd, float(alphas[best]), dict(zip(alphas.tolist(), (-err).tolist())))
