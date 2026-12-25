import numpy as np

from src.schira_encoding.global_channel_model import fit_global_channel_ridge
from src.schira_encoding.readouts import channel_ridge_residuals_without, fit_flat_shared, predict_flat

RNG = np.random.default_rng(0)
G = np.repeat(list("abcdef"), 12)


def test_residuals_without_match_a_real_refit():
    x = RNG.normal(size=(72, 5, 1, 9)).astype(np.float32)
    y = np.einsum("ncp,c->np", x[:, :, 0], np.arange(5.0)) + 2 + RNG.normal(size=(72, 9))
    kw = dict(valid=np.ones((1, 9), bool), alphas=[30.0], standardize_features=False)
    base = fit_global_channel_ridge(x, y[:, None], **kw)
    got = channel_ridge_residuals_without(x, y, G, base)["c"]
    ref = fit_global_channel_ridge(x[G != "c"], y[G != "c"][:, None], **kw)
    want = y - (np.einsum("ncp,c->np", x[:, :, 0], ref.weights) + ref.intercept)
    assert np.allclose(got, want, atol=1e-4)


def test_shared_penalty_small_for_signal_none_for_noise():
    stim = RNG.normal(size=(6, 2, 8)); x = np.repeat(stim, 12, 0).reshape(72, -1) + .3 * RNG.normal(size=(72, 16))
    w = RNG.normal(size=(16, 4)); alphas = np.logspace(-2, 6, 9)
    m = fit_flat_shared(x.astype(np.float32).copy(), x @ w, G, alphas, n_channels=2)
    assert len(np.unique(m.alpha)) == 1 and m.alpha[0] <= 1
    assert np.corrcoef(predict_flat(x.astype(np.float32), m).ravel(), (x @ w).ravel())[0, 1] > .99
    noise = np.repeat(RNG.normal(size=(6, 300)), 12, 0)               # 300 pixels, so not by chance; a map per stimulus, unrelated to the features
    m = fit_flat_shared(x.astype(np.float32).copy(), noise, G, alphas, n_channels=2)
    assert m.alpha[0] >= 1e2
