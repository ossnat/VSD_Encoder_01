#!/usr/bin/env python3
"""How clean are the letter trials of 201118a, next to the same letters in 201118c and d (and the shape sessions)?

Uses only recorded data (raw H5 trials, own camera; the central 35 px disk). No model, no Schira map.

Per session, averaged over stimuli:
* pair_r        r between two single trials of the same stimulus (does not depend on the number of trials)
* pair_r_other  the same for trials of different stimuli; pair_r - pair_r_other is the stimulus-specific part
* ceil1, ceil15 expected r of a single trial / a 15-trial mean map with the true map (from pair_r)
* amp           evoked amplitude (window mean minus pre-stimulus mean, 1e-3) on the strongest 10% pixels, picked on
                the other half of the trials; noise = s.d. over trials on those pixels; pre_sd = pre-stimulus frame s.d.
* identify      a trial is assigned to the stimulus whose mean map (that trial left out) it resembles most
Also: whole-disk time courses and bad-frame counts (frame-to-frame jump > 8 robust s.d. of the session).

    scripts/py tools/stimulus_audit/letter_session_quality.py
"""
from __future__ import annotations
import h5py, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.paths import project_root, resolve_data_path
from src.session_register.raw_blank import disk_mask

repo = project_root(); OUT = repo / "Reports/ISFN_Poster/letter_session_quality"; OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046/manifest.parquet", repo))
M = disk_mask(radius_px=35.0).ravel(); rng = np.random.default_rng(0)
z = lambda a: (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
rows, keep = [], {}
for s, g in d.groupby("h5_session"):
    g = g.sort_values("trial_global_id"); X, T, P = [], [], []
    with h5py.File(resolve_data_path(g.target_file.iloc[0], repo)) as f:
        for n in g.trial_dataset:
            v = f[n][:, :80].astype(np.float64)
            X.append(v[:, 35:46].mean(1) - v[:, 5:26].mean(1)); T.append(np.nanmean(v[M], 0) * 1e3)
            P.append(np.nanmedian(v[M][:, 5:26].std(1)) * 1e3)
    X, T, P = np.array(X) * 1e3, np.array(T), np.array(P)
    lab = g.condition.to_numpy(); ok = M & np.isfinite(X).all(0); Y = X[:, ok]
    R = np.corrcoef(Y); same = lab[:, None] == lab[None]; off = ~np.eye(len(Y), dtype=bool)
    w = np.mean([R[np.ix_(lab == c, lab == c)][~np.eye((lab == c).sum(), dtype=bool)].mean() for c in set(lab) if (lab == c).sum() > 1])
    amp, noise, hit = [], [], []
    for c in set(lab):
        i = np.flatnonzero(lab == c)
        if len(i) < 3: continue
        for _ in range(20):
            p = rng.permutation(i); h = len(p) // 2; top = Y[p[:h]].mean(0); top = top >= np.quantile(top, .9)
            amp.append(Y[p[h:]][:, top].mean()); noise.append(Y[p[h:]][:, top].std(0, ddof=1).mean() if len(p) - h > 1 else np.nan)
    cs = sorted(set(lab))
    for k in range(len(Y)):
        m = np.array([Y[(lab == c) & (np.arange(len(Y)) != k)].mean(0) if ((lab == c) & (np.arange(len(Y)) != k)).any() else np.full(Y.shape[1], np.nan) for c in cs])
        hit.append(cs[int(np.nanargmax([np.corrcoef(Y[k], q)[0, 1] for q in m]))] == lab[k])
    J = np.abs(np.diff(T[:, 3:75], axis=1)); med = np.median(J); mad = 1.4826 * np.median(np.abs(J - med)); bad = J > med + 8 * mad
    rel = lambda n: np.sqrt(max(n * w / (1 + (n - 1) * w), 0))
    b = T - T[:, 5:26].mean(1, keepdims=True)
    rows.append(dict(session=s, trials=len(Y), stimuli=len(cs), trials_per_stim=len(Y) / len(cs), pair_r=w, pair_r_other=R[~same & off].mean() if len(cs) > 1 else np.nan,
        specific=w - R[~same & off].mean() if len(cs) > 1 else np.nan, ceil1=rel(1), ceil15=rel(15), amp=np.mean(amp), noise=np.nanmean(noise), snr=np.mean(amp) / np.nanmean(noise),
        pre_sd=np.median(P), identify=np.mean(hit), chance=1 / len(cs), trials_bad_frames=int(bad.any(1).sum()), nan_px=int((M & ~np.isfinite(X).all(0)).sum())))
    if s.startswith("201118"): keep[s] = (X, lab, b, dict(zip(g.condition, g.stimulus_text)))
t = pd.DataFrame(rows); t.round(3).to_csv(OUT / "sessions.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(t.round(3).to_string(index=False))
L = sorted(set(keep["201118d"][1])); fig, ax = plt.subplots(3, 7, figsize=(19, 8.2))
for r, (s, (X, lab, b, nm)) in enumerate(sorted(keep.items())):
    ms = [np.where(M, X[lab == c].mean(0), np.nan) for c in L]; hi = np.nanpercentile(np.array(ms), 99.5)
    for k, (c, m) in enumerate(zip(L, ms)):
        ax[r, k].imshow(m.reshape(100, 100), cmap="RdBu_r", vmin=-hi, vmax=hi); ax[r, k].set_title(f"{s}  {nm[c].split()[-1]}  (n={(lab == c).sum()})", fontsize=11); ax[r, k].axis("off")
    ax[r, 6].plot(b.T, color=".75", lw=.5); ax[r, 6].plot(b.mean(0), "k", lw=2); ax[r, 6].axvspan(35, 46, color="orange", alpha=.25); ax[r, 6].set(title="time course, disk mean (1e-3)", ylim=(-3, 5), xlabel="frame")
fig.tight_layout(); fig.savefig(OUT / "letters_by_session.png", dpi=110)
