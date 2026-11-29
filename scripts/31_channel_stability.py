#!/usr/bin/env python3
"""How stable are the channel weights of the global channel ridge? Same model as scripts 20/21, refit under changes.

Ridge has one exact solution for given data and alpha (no starting point, no randomness), so instability can only come
from the data, from alpha, and from correlated channels trading weight. This script refits under:

* bootstrap over stimuli   resample whole stimuli with replacement (``--n-boot`` times): which channels stay in the top
* alpha                    every alpha of the config grid
* session                  leave one recording session out (sessions have at most 6 stimuli, too few to fit alone)
* trial halves             odd vs even trials of every (stimulus, date)

The data enter only through sums per (stimulus, date, trial half) -- counts, channel sums, the channel x channel and
channel x VSD products over the fit pixels -- so every refit is a weighted sum of those plus one small solve. The
features are read once.

Writes into ``<results root>/<model>_<layer>__anchor-<anchor>/channel_stability_<pairs>/``:
``channel_stability.csv`` (per channel: reference weight and rank, bootstrap CI, how often in the top, sign agreement),
``conditions.csv`` (per refit: overlap of its top channels with the reference and the rank correlation of all weights),
``stability.png``.

Example::

  scripts/py scripts/31_channel_stability.py --model-config configs/models/vgg16.yaml --feature-layer block1_prepool
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from src.DL_features.schema import model_slug
from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.loss_roi import parse_loss_roi_arg, resolve_loss_roi
from src.paths import project_root, resolve_data_path
from src.schira_encoding.io import build_schira_xy, resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.schema import lut_path, warped_feature_dir
from src.stimuli.identity import attach_stimulus_ids


def _yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text()) or {}


# ---------------------------------------------------------------- sufficient statistics and the ridge solve

def group_stats(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    c = x.shape[1]
    xp = x[:, :, mask].transpose(0, 2, 1).reshape(-1, c).astype(np.float64)
    yp = y[:, mask].reshape(-1).astype(np.float64)
    ok = np.isfinite(yp) & np.isfinite(xp).all(axis=1)
    xp, yp = xp[ok], yp[ok]
    return dict(n=float(len(yp)), sx=xp.sum(0), sy=float(yp.sum()), sxx=xp.T @ xp, sxy=xp.T @ yp)


def ridge_from_stats(stats: list[dict], weights: np.ndarray, alpha: float) -> np.ndarray:
    """Standardized-feature ridge with intercept (as ``fit_global_channel_ridge``) from weighted group sums."""
    n = sum(w * s["n"] for w, s in zip(weights, stats) if w)
    sx = sum(w * s["sx"] for w, s in zip(weights, stats) if w)
    sy = sum(w * s["sy"] for w, s in zip(weights, stats) if w)
    sxx = sum(w * s["sxx"] for w, s in zip(weights, stats) if w)
    sxy = sum(w * s["sxy"] for w, s in zip(weights, stats) if w)
    mu = sx / n
    gram = sxx - n * np.outer(mu, mu)                    # centred
    rhs = sxy - mu * sy
    sd = np.sqrt(np.maximum(np.diag(gram) / n, 0))
    d = 1.0 / np.where(sd < 1e-8, 1.0, sd)
    return np.linalg.solve(d[:, None] * gram * d[None, :] + alpha * np.eye(len(d)), d * rhs)


def channel_correlation(stats: list[dict]) -> np.ndarray:
    n = sum(s["n"] for s in stats)
    mu = sum(s["sx"] for s in stats) / n
    cov = sum(s["sxx"] for s in stats) / n - np.outer(mu, mu)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    return cov / np.outer(sd, sd)


def _top(w: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.abs(w))[:k]


# ---------------------------------------------------------------- main

def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=repo / "configs/schira_encoding/default.yaml")
    ap.add_argument("--model-config", type=Path, default=repo / "configs/models/vgg16.yaml")
    ap.add_argument("--feature-layer", default="block1_prepool")
    ap.add_argument("--pairs", choices=["all", "non_letters"], default="all",
                    help="trials to use: all, or without letters (the training set of leave-all-letters-out)")
    ap.add_argument("--alpha", type=float, default=100.0, help="reference alpha (the value the runs chose)")
    ap.add_argument("--n-top", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = _yaml(args.config)
    win = _yaml(repo / cfg.get("window_config", "configs/windows/evoked_35_46.yaml"))
    model_cfg = _yaml(args.model_config)
    monkey, schira_set, anchor = str(cfg["monkey"]), str(cfg["schira_set"]), str(cfg["anchor_session"])
    spatial = tuple(int(v) for v in cfg["spatial_size"])
    slug, layer = model_slug(model_cfg), args.feature_layer
    canvas = int(_yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).get("canvas_size", 210))
    out_root = resolve_output_root(cfg["paths"]["schira_encoding_root"], repo)
    lut = SchiraLUT.load(lut_path(out_root, monkey, schira_set=schira_set, anchor_session=anchor,
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    mode, path = parse_loss_roi_arg(str(cfg.get("loss_roi", "noise_ceiling_hull")))
    roi, _ = resolve_loss_roi(mode=mode, mask_path=path, repo=repo, spatial_size=spatial, disk_radius=50)
    mask = lut.valid & (np.asarray(roi, bool) if roi is not None else True)
    alphas = [float(a) for a in (cfg.get("global_channel_ridge") or {}).get("alphas", [args.alpha])]

    window_id = str(win["window_id"])
    pairs = pd.read_parquet(encoding_pairs_manifest_path(
        resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), monkey, window_id))
    pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists].copy())
    if args.pairs == "non_letters":
        pairs = pairs[~pairs.stimulus_id.astype(str).str.startswith("letter_")]
    pairs = pairs.reset_index(drop=True)
    pairs["half"] = pairs.groupby(["stimulus_id", "date"]).cumcount() % 2
    xy_kw = dict(repo=repo, out_root=out_root, monkey=monkey, model_slug=slug, feature_layer=layer,
                 schira_set=schira_set, anchor_session=anchor, spatial_size=spatial,
                 register_root=resolve_output_root(cfg["paths"]["session_register_root"], repo))

    keys, stats = [], []
    groups = list(pairs.groupby(["stimulus_id", "date", "half"]))
    for i, ((sid, date, half), g) in enumerate(groups):
        x, y = build_schira_xy(g, **xy_kw)
        keys.append((str(sid), str(date), int(half)))
        stats.append(group_stats(x, y, mask))
        if (i + 1) % 50 == 0 or i + 1 == len(groups):
            print(f"  read {i + 1}/{len(groups)} groups", flush=True)
    gk = pd.DataFrame(keys, columns=["stimulus_id", "date", "half"])
    ones = np.ones(len(stats))
    k = args.n_top

    w_ref = ridge_from_stats(stats, ones, args.alpha)
    top_ref = _top(w_ref, k)
    conds: list[tuple[str, str, np.ndarray]] = []           # (family, label, weights)
    for a in alphas:
        conds.append(("alpha", f"alpha {a:g}", ridge_from_stats(stats, ones, a)))
    for date in sorted(gk.date.unique()):
        conds.append(("session", f"without {date}", ridge_from_stats(stats, (gk.date != date).to_numpy(float),
                                                                     args.alpha)))
    for h, lab in ((1, "odd trials"), (0, "even trials")):
        conds.append(("half", lab, ridge_from_stats(stats, (gk.half == h).to_numpy(float), args.alpha)))

    rng = np.random.default_rng(args.seed)
    stim = gk.stimulus_id.unique()
    boot = []
    for _ in range(args.n_boot):
        counts = pd.Series(rng.choice(stim, size=len(stim), replace=True)).value_counts()
        boot.append(ridge_from_stats(stats, gk.stimulus_id.map(counts).fillna(0).to_numpy(float), args.alpha))
    boot = np.stack(boot)

    def agree(w):
        return (len(set(_top(w, k)) & set(top_ref)) / k, float(spearmanr(w, w_ref)[0]))

    rows = [dict(family=f, condition=lab, top_overlap=agree(w)[0], spearman_all_weights=agree(w)[1],
                 top_channels=" ".join(map(str, _top(w, k)))) for f, lab, w in conds]
    bo = np.array([agree(w) for w in boot])
    rows.append(dict(family="bootstrap", condition=f"bootstrap stimuli (n={args.n_boot}), mean",
                     top_overlap=bo[:, 0].mean(), spearman_all_weights=bo[:, 1].mean(), top_channels=""))
    cond_df = pd.DataFrame(rows)

    corr = channel_correlation(stats)
    np.fill_diagonal(corr, np.nan)
    in_top = np.zeros(len(w_ref))
    for w in boot:
        in_top[_top(w, k)] += 1
    rank = np.argsort(np.argsort(-np.abs(w_ref))) + 1
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    partner = np.nanargmax(np.abs(corr), axis=1)
    ch_df = pd.DataFrame(dict(
        channel=np.arange(len(w_ref)), weight=w_ref, rank=rank, boot_ci_low=lo, boot_ci_high=hi,
        boot_in_top=in_top / len(boot), boot_same_sign=(np.sign(boot) == np.sign(w_ref)).mean(0),
        most_correlated_channel=partner, its_correlation=corr[np.arange(len(w_ref)), partner],
    )).sort_values("rank")

    out = out_root / warped_feature_dir(out_root, monkey, model_slug=slug, feature_layer=layer,
                                        schira_set=schira_set, anchor_session=anchor).name / \
        f"channel_stability_{args.pairs}"
    out.mkdir(parents=True, exist_ok=True)
    ch_df.to_csv(out / "channel_stability.csv", index=False)
    cond_df.to_csv(out / "conditions.csv", index=False)
    print(cond_df[["condition", "top_overlap", "spearman_all_weights"]].to_string(index=False, float_format="%.2f"))
    print(ch_df.head(k + 5).to_string(index=False, float_format="%.3g"))
    plot(ch_df, cond_df, conds, w_ref, corr, k, out / "stability.png",
         f"{slug}/{layer} · anchor {anchor} · {args.pairs} trials ({len(pairs)} trials, {len(stim)} stimuli) · "
         f"reference alpha {args.alpha:g}")
    print(f"Wrote {out}")


def plot(ch_df, cond_df, conds, w_ref, corr, k, out, head, n_show=20):
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.45, wspace=0.22, left=0.06, right=0.97,
                          top=0.9, bottom=0.17)

    # A: reference weights with bootstrap CI, and how often each channel is in the top k
    show = ch_df.head(n_show)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(show))
    col = np.where(show.weight > 0, "#c44e52", "#4c72b0")
    ax.bar(x, show.weight, color=col, alpha=0.85)
    ax.errorbar(x, show.weight, yerr=[show.weight - show.boot_ci_low, show.boot_ci_high - show.weight], fmt="none",
                ecolor="k", lw=0.8, capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(k - 0.5, color="0.5", ls=":", lw=0.8)
    ax.set_xticks(x, [f"ch {c}" for c in show.channel], rotation=60, fontsize=7.5)
    ax.set_ylabel("weight (standardized channel)", fontsize=8); ax.tick_params(axis="y", labelsize=7)
    for xi, f in zip(x, show.boot_in_top):
        ax.text(xi, ax.get_ylim()[1], f"{100 * f:.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax.set_title(f"A. Top {n_show} channels: weight with 95% bootstrap interval (resampling stimuli)\n"
                 f"numbers above: % of bootstrap fits in which the channel is in the top {k}", fontsize=8.5, pad=14)

    # B: rank of each channel in each condition
    fam_cond = [(lab, w) for _, lab, w in conds]
    union = list(dict.fromkeys(list(_top(w_ref, k)) + [c for _, w in fam_cond for c in _top(w, k)]))[:30]
    mat = np.full((len(union), len(fam_cond) + 1), np.nan)
    for j, w in enumerate([w_ref] + [w for _, w in fam_cond]):
        r = np.argsort(np.argsort(-np.abs(w))) + 1
        mat[:, j] = [r[c] if r[c] <= k else np.nan for c in union]
    ax = fig.add_subplot(gs[:, 1])
    ax.imshow(np.where(np.isnan(mat), np.nan, k + 1 - mat), cmap="viridis", vmin=0, vmax=k, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        if np.isfinite(v):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=6.5, color="w" if v > k / 2 else "k")
    ax.set_xticks(range(mat.shape[1]), ["reference"] + [lab for lab, _ in fam_cond], rotation=70, ha="right",
                  fontsize=7)
    ax.set_yticks(range(len(union)), [f"ch {c}" for c in union], fontsize=7)
    ax.set_title(f"B. Rank of each channel in each refit (blank = not in the top {k})", fontsize=8.5)

    # C: agreement of each refit with the reference
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(cond_df))
    ax.bar(x - 0.2, cond_df.top_overlap, 0.4, label=f"share of the reference top {k} kept", color="#55a868")
    ax.bar(x + 0.2, cond_df.spearman_all_weights, 0.4, label="rank correlation of all weights", color="#8172b2")
    ax.set_xticks(x, cond_df.condition, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(min(0, cond_df.spearman_all_weights.min() - 0.05), 1.05)
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="lower left"); ax.tick_params(axis="y", labelsize=7)
    top = ch_df.head(k)
    pairs_txt = [f"ch {a}~{b} ({r:+.2f})" for a, b, r in
                 zip(top.channel, top.most_correlated_channel, top.its_correlation)]
    txt = "\n".join(", ".join(pairs_txt[i:i + 5]) for i in range(0, len(pairs_txt), 5))
    ax.set_title("C. Agreement of each refit with the reference\nmost correlated partner of each top channel "
                 "(over the fit samples):\n" + txt, fontsize=7.5)
    fig.suptitle(f"Channel weight stability\n{head}", fontsize=10)
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
