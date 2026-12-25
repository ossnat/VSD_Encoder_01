import numpy as np

from src.schira_encoding.global_channel_model import fit_global_channel_ridge, predict_global_channel_ridge
from src.schira_encoding.loso_penalty import choose_global, collapse, fit_gain_shared, fit_local_shared
from src.schira_encoding.readouts import _gain_als, fit_local, predict_gain, predict_local

RNG = np.random.default_rng(1)
N_ROWS, C, P = 14, 6, 25
REP = RNG.integers(3, 9, N_ROWS)
KEY = np.repeat(np.arange(N_ROWS), REP)
GROUP = np.array(list("aabbccddeeffgg"))[KEY]
X = np.repeat(RNG.normal(size=(N_ROWS, C, P)) + RNG.normal(size=(1, C, P)), REP, 0)
Y = (np.einsum("ncp,c->np", X, RNG.normal(size=C)) * RNG.uniform(.5, 1.5, P) + RNG.normal(size=P) + 2 * RNG.normal(size=(len(KEY), P)))
ALPHAS = np.logspace(-1, 4, 6)
D = collapse(X, Y, GROUP, KEY)


def brute(fit_predict):
    """The rule written out trial by trial: average training map + centred model output, without the left-out stimulus."""
    err = np.zeros(len(ALPHAS))
    for g in np.unique(GROUP):
        v, f = GROUP == g, GROUP != g
        for i, a in enumerate(ALPHAS):
            p = fit_predict(f, a)
            err[i] += ((Y[v] - Y[f].mean(0) - (p[v] - p[f].mean(0))) ** 2).mean() / 7
    return err


def test_c_plus_1_choice_matches_refits():
    sd = X.std((0, 2))                                                # features scaled on all training trials, as in the module
    xs = (X / sd[None, :, None])[:, :, None]

    def fp(f, a):
        m = fit_global_channel_ridge(xs[f], Y[f][:, None], valid=np.ones((1, P), bool), alphas=[a], standardize_features=False)
        return np.einsum("ncp,c->np", xs[:, :, 0], m.weights)
    best, err = choose_global(D, ALPHAS)
    want = brute(fp)
    assert np.ptp(err) > 1e-3 and np.allclose(err - err.min(), want - want.min(), atol=1e-5) and best == ALPHAS[want.argmin()]


def test_pixel_wise_matches_old_fit_at_the_chosen_penalty():
    m = fit_local_shared(D, ALPHAS, chunk=7)
    assert len(np.unique(m.alpha)) == 1
    old = fit_local(X, Y, np.arange(len(Y)) < 5, [m.alpha[0]])
    assert np.allclose(predict_local(X, m), predict_local(X, old), atol=1e-8)
    sd = np.sqrt(((X - X.mean(0)) ** 2).mean((0, 2)))

    def fp(f, a):
        out = np.empty_like(Y)
        for p in range(P):
            xc = (X[f, :, p] - X[f, :, p].mean(0)) / sd
            w = np.linalg.solve(xc.T @ xc + a * np.eye(C), xc.T @ (Y[f, p] - Y[f, p].mean()))
            out[:, p] = X[:, :, p] / sd @ w
        return out
    assert m.alpha[0] == ALPHAS[brute(fp).argmin()]


def test_gain_matches_trialwise_als_and_finds_the_gains():
    m = fit_gain_shared(D, ALPHAS, n_iter=300, tol=1e-9)
    xs = (X - X.mean(0)) / m.sd[None, :, None]
    w, g = _gain_als(xs, Y - Y.mean(0), m.alpha, np.ones(P), n_iter=300, tol=1e-9)
    want = Y.mean(0) + g * np.einsum("ncp,c->np", xs, w)
    assert np.allclose(predict_gain(X, m), want, atol=1e-4)
