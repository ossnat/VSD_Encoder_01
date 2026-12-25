#!/usr/bin/env python3
"""Movement in single trials: how strongly does a trial map carry the vessel pattern?

A shift of the brain by (dr, dc) px between baseline and response changes the normalised signal by
-(dr, dc) . grad(log vessel image). Each trial's fine detail (Gaussian high-pass, 3 px) is regressed on that gradient of
the session's own raw blank image; ``artefact`` is the s.d. of the fitted pattern on the 10% pixels with the
steepest vessel edges (1e-3, same units as the response) and ``shift`` the fitted movement in px. No model is used.

    scripts/py tools/stimulus_audit/letter_session_movement.py
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import h5py, numpy as np, pandas as pd, yaml
from scipy.ndimage import gaussian_filter as gf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.paths import project_root, resolve_data_path
from src.session_register.raw_blank import disk_mask, index_raw_blanks, session_image

repo = project_root(); OUT = repo / "Reports/ISFN_Poster/letter_session_quality"
M2 = disk_mask(radius_px=35.0); M = M2.ravel(); w = gf(M2.astype(float), 3)
def hp(a): return np.where(M2, a - gf(np.where(M2, a, 0), 3) / np.maximum(w, 1e-6), 0)

def load(a):
    s, f, names = a
    with h5py.File(f) as h:
        return s, np.array([(lambda v: v[:, 30:].mean(1) - v[:, :21].mean(1))(h[n][:, 5:46].astype(np.float64)) for n in names]) * 1e3

def stats(X, lab):
    Y = X[:, M]; R = np.corrcoef(Y); same = lab[:, None] == lab[None]; np.fill_diagonal(R, np.nan)
    cs = [c for c in sorted(set(lab)) if (lab == c).sum() > 1]
    p = np.mean([np.nanmean(R[np.ix_(lab == c, lab == c)]) for c in cs]); q = np.nanmean(R[~same])
    hit = [cs[int(np.argmax([np.corrcoef(Y[k], Y[(lab == c) & (np.arange(len(Y)) != k)].mean(0))[0, 1] for c in cs]))] == lab[k] for k in range(len(Y)) if lab[k] in cs]
    return dict(n=len(Y), min_per_stim=min((lab == c).sum() for c in set(lab)), pair_r=p, specific=p - q, identify=np.mean(hit))

if __name__ == "__main__":
    cfg = yaml.safe_load((repo / "experiments/session_register/configs/raw_blank.yaml").read_text())
    raw = index_raw_blanks(resolve_data_path(cfg["raw_dir"], repo), frames=tuple(cfg["frames"]), year=str(cfg["year"]))
    d = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046/manifest.parquet", repo)).sort_values("trial_global_id")
    G = {s: g for s, g in d.groupby("h5_session") if s in raw}
    with ProcessPoolExecutor(4) as ex:
        maps = dict(ex.map(load, [(s, resolve_data_path(g.target_file.iloc[0], repo), list(g.trial_dataset)) for s, g in G.items()]))
    trials, table = [], []
    for s, g in G.items():
        X = np.where(M, maps[s], 0); gr = np.gradient(gf(np.log(np.asarray(session_image(raw[s]), float).reshape(100, 100)), .7))
        A = np.stack([hp(v)[M2] for v in gr], 1); edge = np.hypot(*A.T); edge = edge >= np.quantile(edge, .9)
        H = np.array([hp(x.reshape(100, 100))[M2] for x in X]); B = np.linalg.lstsq(A, H.T, rcond=None)[0]; F = (A @ B).T
        art = F[:, edge].std(1); r2 = 1 - ((H - F) ** 2).sum(1) / (H ** 2).sum(1); lab = g.condition.to_numpy()
        trials.append(pd.DataFrame(dict(session=s, trial_global_id=g.trial_global_id, letter=g.stimulus_text, artefact=art, shift_px=np.hypot(*B) / 1e3, r2=r2)))
        for name, k in {"all": art < np.inf, "<1.0": art < 1, "<0.5": art < .5}.items():
            if k.sum() > 5: table.append(dict(session=s, keep=name, art_median=np.median(art), **stats(X[k], lab[k])))
        if s.startswith("201118"): maps[s] = (X, lab, art)
    T = pd.concat(trials); T.to_csv(OUT / "movement_per_trial.csv", index=False); t = pd.DataFrame(table).round(3); t.to_csv(OUT / "movement_sessions.csv", index=False)
    pd.set_option("display.width", 200); print(t.to_string(index=False)); L = T[T.session.str.startswith("201118")]
    print(T.groupby("session")[["artefact", "shift_px", "r2"]].quantile([.5, .9]).unstack().round(3).to_string())
    print(L.assign(clean=L.artefact < .5, mild=L.artefact < 1).groupby(["session", "letter"])[["clean", "mild"]].agg(["sum", "count"]).to_string())
    fig, ax = plt.subplots(3, 6, figsize=(16, 8.4)); nm = dict(zip(d[d.h5_session == "201118d"].condition, d[d.h5_session == "201118d"].stimulus_text))
    for r, s in enumerate(["201118a", "201118c", "201118d"]):
        X, lab, art = maps[s]
        for a, c in zip(ax[r], sorted(nm)):
            k = (lab == c) & (art < .5); a.axis("off"); a.set_title(f"{s} {nm[c].split()[-1]}: {k.sum()} of {(lab == c).sum()} trials", fontsize=11)
            if k.any(): m = np.where(M, X[k].mean(0), np.nan); h = np.nanpercentile(m, 99.5); a.imshow(m.reshape(100, 100), cmap="RdBu_r", vmin=-h, vmax=h)
    fig.tight_layout(); fig.savefig(OUT / "letters_low_movement.png", dpi=100)
