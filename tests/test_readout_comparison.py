"""Readout comparison: per-pixel solvers match sklearn Ridge; the alternating (gain, factorized) readouts recover a
simulated model of their own form; noise ceilings equal the r of the true-mean predictor."""
import numpy as np
from sklearn.linear_model import Ridge

from src.evaluation.readout_metrics import METRICS, compute_metrics
from src.schira_encoding.readouts import (
    _fact_als,
    _standardize_flat,
    fit_factorized,
    fit_flat,
    fit_gain,
    fit_local,
    predict_factorized,
    predict_flat,
    predict_gain,
    predict_local,
)


def _data(seed=0, n=60, c=5, p=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, c, p))
    y = np.einsum("ncp,cp->np", x, rng.normal(size=(c, p))) + 0.5 * rng.normal(size=(n, p))
    val = np.zeros(n, bool)
    val[:12] = True
    return x, y, val


def test_local_matches_sklearn_at_chosen_alpha():
    x, y, val = _data()
    m = fit_local(x, y, val, [0.1, 1, 10, 100])
    xc = x - x.mean(0, keepdims=True)
    sd = np.sqrt((xc ** 2).mean(axis=(0, 2)))                    # one s.d. per channel over trials and pixels
    for p in range(y.shape[1]):
        xs = xc[:, :, p] / sd
        ref = Ridge(alpha=m.alpha[p]).fit(xs, y[:, p])
        assert np.allclose(predict_local(x, m)[:, p], ref.predict(xs))


def test_flat_dual_matches_sklearn_at_chosen_alpha():
    rng = np.random.default_rng(1)
    n, f, p = 50, 40, 6
    x = rng.normal(size=(n, f)).astype(np.float32)
    y = x @ rng.normal(size=(f, p)) + rng.normal(size=(n, p))
    val = np.zeros(n, bool)
    val[:10] = True
    m = fit_flat(x.copy(), y, val, [0.1, 1, 10, 100], n_channels=4)   # F = 4 channels x 10 positions
    xc = x - x.mean(0)
    sd = np.repeat(np.sqrt((xc.reshape(n, 4, 10) ** 2).mean(axis=(0, 2))), 10)
    xs = xc / sd
    for j in range(p):
        ref = Ridge(alpha=m.alpha[j]).fit(xs.astype(np.float64), y[:, j])
        assert np.allclose(predict_flat(x, m)[:, j], ref.predict(xs), atol=1e-4)


def _residual_data(seed=11, n=60, c=4, s=10, p=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, c * s)).astype(np.float32)
    w0 = rng.normal(size=(c * s, p))                                # a first stage linear in the same features
    y = x @ (w0 + 0.3 * rng.normal(size=w0.shape)) + rng.normal(size=(n, p))
    val = np.zeros(n, bool)
    val[:12] = True
    return x, y, w0, val


def test_residual_ridge_is_ridge_shrunk_towards_first_stage():
    """base + ridge on residuals minimizes |y - xW|² + a |W - W_base|² (on the standardized features)."""
    x, y, w0, val = _residual_data()
    base = x @ w0
    m = fit_flat(x.copy(), y - base, val, [10.0], n_channels=4)
    got = base + predict_flat(x, m)
    xc = (x - x.mean(0)).astype(np.float64)
    sd = m.sd.astype(np.float64)
    xs, prior = xc / sd, w0 * sd[:, None]
    w = np.linalg.solve(xs.T @ xs + 10.0 * np.eye(xs.shape[1]), xs.T @ (y - y.mean(0)) + 10.0 * prior)
    np.testing.assert_allclose(got, xs @ w + y.mean(0), atol=1e-4)


def test_residual_ridge_limits():
    """No correction leaves the first stage (plus an intercept); a constant first stage gives the plain ridge."""
    x, y, w0, val = _residual_data()
    base = x @ w0
    m = fit_flat(x.copy(), y - base, val, [], n_channels=4, allow_zero=True)
    assert np.isinf(m.alpha).all() and np.all(m.dual == 0)
    np.testing.assert_allclose(base + predict_flat(x, m), base + (y - base).mean(0))
    grid = [0.1, 1, 10, 100]
    plain, const = fit_flat(x.copy(), y, val, grid, n_channels=4), fit_flat(x.copy(), y - 5.0, val, grid, n_channels=4)
    assert np.array_equal(plain.alpha, const.alpha)
    np.testing.assert_allclose(predict_flat(x, const) + 5.0, predict_flat(x, plain), atol=1e-8)


def test_y_select_only_chooses_the_penalty():
    x, y, _, val = _residual_data()
    grid = [0.1, 1, 10, 100, 1000]
    other = np.random.default_rng(0).normal(size=y.shape)
    m = fit_flat(x.copy(), y, val, grid, n_channels=4, y_select=other)
    assert np.array_equal(m.alpha, fit_flat(x.copy(), other, val, grid, n_channels=4).alpha)
    one = fit_flat(x.copy(), y[:, :1], val, [m.alpha[0]], n_channels=4)
    np.testing.assert_allclose(m.dual[:, :1], one.dual)


def test_ceilings_equal_true_mean_predictor():
    rng = np.random.default_rng(3)
    k, p = 13, 600
    nk = rng.integers(20, 120, k)
    mu = rng.normal(size=(k, p))
    rows = np.repeat(np.arange(k), nk)
    true = mu[rows]
    y = true + 2.0 * rng.normal(size=true.shape)
    s = compute_metrics(y, true, rows.astype(str))["summary"]
    for key, _ in METRICS:
        assert abs(s[key] - s[f"{key}_ceiling"]) < 0.03, key


def _r(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def test_gain_recovers_simulated_gain_model():
    rng = np.random.default_rng(4)
    n, c, p = 200, 6, 40
    x = rng.normal(size=(n + 50, c, p))
    w, g = rng.normal(size=c), rng.uniform(0.2, 2.0, p)
    y = g[None] * np.einsum("ncp,c->np", x, w) + 0.1 * rng.normal(size=(n + 50, p))
    val = np.zeros(n, bool)
    val[:40] = True
    m = fit_gain(x[:n], y[:n], val, np.logspace(-2, 4, 7))
    assert abs(np.sqrt(np.mean(m.gain ** 2)) - 1) < 1e-6           # gauge: RMS gain 1
    assert _r(m.gain, g) > 0.99
    assert _r(predict_gain(x[n:], m), y[n:]) > 0.98


def test_factorized_recovers_simulated_rank1_model():
    rng = np.random.default_rng(5)
    n, c, s, p = 300, 4, 9, 5
    x = rng.normal(size=(n + 60, c * s)).astype(np.float32)
    a, mm = rng.normal(size=(p, c)), rng.normal(size=(p, s))
    wt = np.einsum("pc,ps->pcs", a, mm).reshape(p, -1)             # rank-1 weights per pixel, channel-major
    y = x @ wt.T + 0.1 * rng.normal(size=(n + 60, p))
    val = np.zeros(n, bool)
    val[:60] = True
    m = fit_factorized(x[:n].copy(), y[:n], val, np.logspace(-2, 4, 7), n_channels=c, chunk=2,
                       n_iter_path=3, n_iter_refit=8)
    assert _r(predict_factorized(x[n:], m), y[n:]) > 0.98


def test_factorized_scale_targets_makes_fit_unit_free():
    """Targets in ΔF/F-like units (1e-4): with scaled targets the fit and its predictions match the unit-scale fit."""
    rng = np.random.default_rng(7)
    n, c, s, p = 300, 4, 9, 5
    x = rng.normal(size=(n + 60, c * s)).astype(np.float32)
    a, mm = rng.normal(size=(p, c)), rng.normal(size=(p, s))
    wt = np.einsum("pc,ps->pcs", a, mm).reshape(p, -1)
    y = x @ wt.T + 0.1 * rng.normal(size=(n + 60, p))
    val = np.zeros(n, bool)
    val[:60] = True
    kw = dict(n_channels=c, chunk=2, n_iter_path=3, n_iter_refit=8, scale_targets=True)
    m1 = fit_factorized(x[:n].copy(), y[:n], val, np.logspace(-2, 4, 7), **kw)
    m2 = fit_factorized(x[:n].copy(), 1e-4 * y[:n], val, np.logspace(-2, 4, 7), **kw)
    assert np.array_equal(m1.alpha, m2.alpha)
    np.testing.assert_allclose(1e4 * predict_factorized(x[n:], m2), predict_factorized(x[n:], m1), rtol=1e-3, atol=1e-3)
    assert _r(predict_factorized(x[n:], m2), y[n:]) > 0.98


def test_factorized_als_objective_does_not_increase():
    rng = np.random.default_rng(6)
    n, c, s, b = 80, 3, 12, 4
    x = rng.normal(size=(n, c * s)).astype(np.float32)
    _standardize_flat(x, c)
    xc = np.ascontiguousarray(x.reshape(n, c, s).transpose(1, 0, 2))       # (C, n, S)
    y = rng.normal(size=(n, b))
    yc = y - y.mean(0)
    lam = np.full(b, 3.0)
    m = np.full((b, s), 1 / np.sqrt(s))
    objs = []
    for _ in range(6):
        a, m = _fact_als(xc, yc, m, lam, 1)
        pred = np.einsum("cns,bc,bs->nb", xc.astype(np.float64), a, m)
        objs.append(((pred - yc) ** 2).sum() + lam[0] * ((a ** 2).sum() + (m ** 2).sum()))
    assert all(o2 <= o1 * (1 + 1e-5) for o1, o2 in zip(objs, objs[1:]))
