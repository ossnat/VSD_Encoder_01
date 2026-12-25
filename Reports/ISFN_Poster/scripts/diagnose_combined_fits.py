#!/usr/bin/env python3
"""Why the full linear part of the combined model fails on some held-out shapes: refit it with one thing changed at a time.

  now          as in the runs: one penalty per pixel, chosen on one random 20% of the training stimuli
  background   'now', only the contribution of image positions away from the shape (plain background)
  loso pixel   one penalty per pixel, chosen by leaving out each TRAINING stimulus in turn
  loso shared  the same, one penalty for all pixels
  bg-sub ...   features minus the image's own plain-background response (median over positions, per channel)
Scores: V1 map r of average + C+1 + full linear part. Test data never enter a choice made by a fit.

    scripts/py Reports/ISFN_Poster/scripts/diagnose_combined_fits.py <fold word> ...
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import importlib
from final_common import REPO, folder, v1_area
from src.paths import resolve_data_path
from src.stimuli.identity import attach_stimulus_ids
from src.schira_encoding.global_channel_model import stimulus_val_rows
from src.schira_encoding.io import resolve_output_root
from src.schira_encoding.readouts import _gram, _standardize_flat
import yaml
m35 = importlib.import_module("35_run_readout_loo")
A = np.logspace(-2, 10, 13); r = lambda a, b: np.corrcoef(a, b)[0, 1]
P = yaml.safe_load((folder("schira_residual", "new-shape", "final5") / "params.yaml").read_text())
px = np.load(folder("schira_residual", "new-shape", "final5") / "fit_pixels.npy"); rr, cc = np.nonzero(px)
p = attach_stimulus_ids(pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)), "contrast")
kept = m35.balanced_trials(p, 100, ["circle", "point"])
CFG = yaml.safe_load((REPO / "configs/schira_encoding/movefix.yaml").read_text())
XY_OUT = resolve_output_root(CFG["paths"]["schira_encoding_root"], REPO)
FEAT = dict(features_root=resolve_data_path(CFG["paths"]["dl_features_stimuli_root"], REPO), monkey="gandalf", slug="vgg16_imagenet", layer="block2")
T = dict(repo=REPO, register_root=resolve_data_path("Data/VSD_Encoder_01/session_register/RAW_201118a", REPO), anchor="201118a", monkey="gandalf", spatial=(100, 100), cache={})
XY = dict(repo=REPO, monkey="gandalf", anchor_session="201118a", spatial_size=(100, 100), feature_layer="block2", register_root=T["register_root"], **{k: P[k] for k in ("model_slug", "schira_set") if k in P})

def solve(K, Y, alphas):
    s, u = np.linalg.eigh(K); s = np.clip(s, 0, None); uy = u.T @ Y
    return [u @ (uy / (s + a)[:, None]) for a in alphas]

def one(fold):
    t0 = time.time(); z = np.load(folder("schira_residual", "new-shape", "final5") / "predictions" / f"{fold}.npz")
    w = np.load(folder("schira_residual", "new-shape", "final5") / "weights" / f"{fold}.npz")
    te = p.set_index("trial_global_id").loc[z["trial_global_id"]].reset_index()
    tr = p[~p.trial_global_id.isin(te.trial_global_id) & p.trial_global_id.isin(kept)]
    if fold.startswith("stimulus__letter"): tr = tr[tr.stimulus_id != te.stimulus_id.iloc[0]]
    tr = tr.reset_index(drop=True); g = tr.stimulus_id.to_numpy(str); val = stimulus_val_rows(tr.stimulus_id, val_fraction=.2, seed=17)
    x, y = m35.schira_xy_on_pixels(tr, rr, cc, out_root=XY_OUT, **XY); y = y[:, 0].astype(float)
    mu, sd, W, b0, a0 = (np.asarray(w[k], float) for k in ("feature_mean", "feature_scale", "w", "intercept", "alpha"))
    n, C, P_ = len(tr), x.shape[1], y.shape[1]
    S = {}                                                    # per training stimulus: sums for refitting C+1 without it
    allp = np.empty_like(y)
    for q in np.unique(g):
        k = g == q; X = ((x[k][:, :, 0] - mu[None, :, None]) / sd[None, :, None]).transpose(0, 2, 1).reshape(-1, C).astype(np.float64); Y = y[k].ravel()
        S[q] = [len(Y), X.sum(0), X.T @ X, Y.sum(), X.T @ Y]; allp[k] = (X @ W.ravel() + b0).reshape(-1, P_)
    def base_without(qs, k):                                  # C+1 (same penalty) without stimuli qs, residuals on rows k
        N, sx, xx, sy, xy = [sum(S[q][i] for q in S if q not in qs) for i in range(5)]
        W2 = np.linalg.solve(xx - np.outer(sx, sx) / N + float(a0) * np.eye(C), xy - sx * sy / N); c = (sy - sx @ W2) / N
        X = ((x[k][:, :, 0] - mu[None, :, None]) / sd[None, :, None]).transpose(0, 2, 1); return y[k] - (X @ W2 + c)
    allrows = np.arange(n); R = y - allp; groups = [([q], g == q) for q in np.unique(g)] + [(list(np.unique(g[val])), val)]
    Rsel = [base_without(qs, allrows) for qs, _ in groups]; del x
    target = z["y"].astype(float).mean(0); avg = z["y_train_mean"].astype(float); c1 = z["yhat_base"].astype(float).mean(0) - z["yhat_base_train_mean"]
    rows = []
    def add(name, e): rows.append(dict(fold=fold[10:], variant=name, map_r=r(target, avg + c1 + e), specific_r=r(target - avg, c1 + e), sd_added=e.std() * 1e3, r_target=r(target - avg - c1, e)))
    rows.append(dict(fold=fold[10:], variant="C+1 only", map_r=r(target, avg + c1), specific_r=r(target - avg, c1)))
    e_run = z["yhat"].astype(float).mean(0) - z["yhat_base"].mean(0) - (z["yhat_train_mean"].astype(float) - z["yhat_base_train_mean"]); add("in the run", e_run)
    for bgsub in (False, True):
        xf = m35.flat_features(tr, **FEAT); xt = m35.flat_features(te.drop_duplicates(["date", "condition"]), **FEAT)
        cnt = te.groupby(["date", "condition"], sort=False).size().to_numpy(float); cnt /= cnt.sum()
        med = lambda v: np.median(v.reshape(len(v), C, -1), 2)
        near = np.abs(xt.reshape(len(xt), C, -1) - med(xt)[:, :, None]).max(1) > 1e-2 * np.abs(xt).max(); near[:, :] = near.any(0)
        h = int(round(near.shape[1] ** .5)); b = np.zeros((h, h), bool); b[:4] = b[-4:] = b[:, :4] = b[:, -4:] = True
        near &= ~b.ravel()[None]                              # image borders count as background
        if bgsub:
            for v in (xf, xt): v -= np.repeat(med(v), v.shape[1] // C, axis=1)
        m, s = _standardize_flat(xf, C); xt = ((xt - m) / s).astype(np.float32); K = _gram(xf, xf); kt = cnt @ _gram(xt, xf)
        far = np.tile(~near[0], C); kfar = cnt @ _gram(xt[:, far], xf[:, far]); del xf, xt
        err = []
        for (qs, k), Rs in zip(groups, Rsel):
            f = ~k; ym = Rs[f].mean(0); D = solve(K[np.ix_(f, f)], Rs[f] - ym, A); kv = K[np.ix_(k, f)]
            err.append(np.stack([*[((kv @ d + ym - Rs[k]) ** 2).mean(0) for d in D], ((ym - Rs[k]) ** 2).mean(0)]))
        full = [*solve(K, R - R.mean(0), A), np.zeros_like(R)]; full = np.stack(full); pre = "bg-sub " if bgsub else ""; cols = np.arange(P_)
        E1, EL = err[-1], np.mean(err[:-1], 0); pick = {"now": E1.argmin(0), "loso pixel": EL.argmin(0), "loso shared": np.full(P_, EL.mean(1).argmin())}
        for name, a in pick.items():
            d = full[a, :, cols].T; add(pre + name, kt @ d)
            if name == "now": e = kfar @ d; add(pre + "background", e); rows[-1]["share"] = e.std() / (kt @ d).std(); rows[-1]["map_r"] = np.nan; rows[-1]["r_with_added"] = r(e, kt @ d)
            if name == "loso shared": rows[-1]["alpha"] = np.append(A, np.inf)[a[0]]
    print(f"{fold} {time.time() - t0:.0f} s", flush=True); return rows

if __name__ == "__main__":
    folds = [f.stem for f in sorted((folder("schira_residual", "new-shape", "final5") / "predictions").glob("*.npz")) if any(a in f.stem for a in sys.argv[1:])]
    d = pd.DataFrame([q for f in folds for q in one(f)]); out = REPO / f"Reports/ISFN_Poster/results/combined_diagnosis_fits__{'_'.join(a for a in sys.argv[1:] if a[0] != '-')}.csv"
    d.round(3).to_csv(out, index=False); print(d.round(2).to_string(index=False))
