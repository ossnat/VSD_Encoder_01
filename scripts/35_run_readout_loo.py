#!/usr/bin/env python3
"""Leave-one-stimulus-out run of one readout, on data identical for every readout (for a fair comparison).

Readouts (``--readout``):
  global     Schira + CNN, global channel ridge: one weight per channel shared by all pixels (C + 1 parameters)
  global_schirafit  "C+1 + learned Schira": per fold, small changes to the Schira map are learned from the training
             trials (src/schira_encoding/geometry_learn.py), then the global readout is fitted on the new map
  local      Schira + CNN, local ridge: own channel weights at every pixel (V·C)
  flattened  ridge over the raw CNN features, no Schira: own weight per feature at every pixel (V·H·W·C)
  schira_residual  two stages: the global readout, then the flattened ridge on its residuals (C + V·H·W·C).
  schirafit_residual  "all-in": schira_residual with the learned Schira map of global_schirafit in its first stage.
             Also saves the first stage's test predictions (``yhat_base``, ``yhat_base_train_mean``)
  gain       Schira + CNN + per-pixel gain: the global channel weights times one gain per pixel (C + V)
  factorized raw CNN features, no Schira: per pixel a channel vector times a spatial map over the feature map
             (V·(H·W + C)); a rank-1 version of the flattened weights
  mean_map   baseline, no image: every test trial is predicted by the mean training map (stimulus-agnostic).
             Its pixel r's are not meaningful (the prediction does not vary between stimuli within a fold).

Same for every readout:
  * folds: leave one stimulus out (``--heldout`` list; script 20's protocol "stimulus"), fit on train + val trials
  * targets: raw window mean maps, warped onto the anchor camera (``paths.session_register_root``)
  * pixels: LUT.valid ∩ ``loss_roi`` ∩ pixels whose registered target is finite in every trial of the run, used to
    fit and to score (the flattened readout does not need the Schira area, it is restricted to it for comparability)
  * penalty: chosen on validation stimuli (20% of the training stimuli, seed 17; global / gain: one penalty by mean
    trial spatial r, local / flattened / factorized: per pixel by MSE), then refit on all training trials
  * the same raw CNN maps (``dl_features_stimuli_root``); Schira readouts use them warped onto the camera

Writes ``params.yaml``, ``fit_pixels.npy``, ``folds.csv`` and ``predictions/<fold>.npz`` (measured and predicted test
trials on the fit pixels, plus the per-pixel means over the fold's training trials of the measured maps and of the
model's predictions, used to give every readout the same per-pixel intercept in ``model_comparison``), then the shared report (``src/evaluation/readout_report.py``, also script 36).

Example::

  scripts/py scripts/35_run_readout_loo.py --readout local --model-config configs/models/vgg16.yaml \\
    --feature-layer block2 --run-tag shapes
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.DL_features.schema import model_slug, stimulus_map_path
from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.loss_roi import parse_loss_roi_arg, resolve_loss_roi
from src.evaluation.readout_report import report_run
from src.loo.folds import (
    FoldSpec,
    build_protocol_b_folds,
    expand_stimulus_id_patterns,
    load_heldout_config,
    strip_train_only_from_protocol_b_test,
)
from src.paths import project_root, resolve_data_path
from src.schira_encoding.global_channel_model import (
    fit_global_channel_ridge,
    fit_with_alpha_selection,
    predict_global_channel_ridge,
    stimulus_val_rows,
)
from src.encoding.stimulus_outline import stimulus_outline
from src.retinotopy.revised import load_revised_geometry
from src.schira_encoding.geometry_learn import learn_geometry
from src.stimuli.render import RenderConfig
from src.schira_encoding.io import build_schira_xy, load_session_transform, load_target_map, resolve_output_root
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.readouts import (
    fit_factorized,
    channel_ridge_residuals_without,
    fit_flat,
    fit_flat_shared,
    fit_gain,
    fit_local,
    fit_local_tied,
    predict_factorized,
    predict_flat,
    predict_gain,
    predict_local,
    tie_groups,
)
from src.schira_encoding.loso_penalty import choose_global, collapse, fit_gain_shared, fit_local_shared
from src.schira_encoding.schema import lut_path
from src.schira_encoding.targets import warp_target_to_anchor
from src.stimuli.identity import STIMULUS_GROUPINGS, attach_stimulus_ids, group_stimulus_id

READOUTS = ("global", "global_schirafit", "local", "flattened", "gain", "factorized", "schira_residual",
            "schirafit_residual", "mean_map")
LEARNED_MAP, TWO_STAGE = ("global_schirafit", "schirafit_residual"), ("schira_residual", "schirafit_residual")


def _yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text()) or {}


def registered_targets(df: pd.DataFrame, *, repo, register_root, anchor, monkey, spatial, cache) -> np.ndarray:
    out = []
    for row in df.itertuples(index=False):
        s = str(row.date)
        if s not in cache:
            cache[s] = load_session_transform(session=s, anchor_session=anchor, monkey=monkey,
                                              register_root=register_root)
        out.append(warp_target_to_anchor(load_target_map(resolve_data_path(row.nc_path, repo), spatial), cache[s]))
    return np.stack(out)


def flat_features(df: pd.DataFrame, *, features_root, monkey, slug, layer) -> np.ndarray:
    keys = list(zip(df.date.astype(str), df.condition.astype(str)))
    uniq = {k: np.load(stimulus_map_path(features_root, monkey, slug, layer, *k)).astype(np.float32).ravel()
            for k in dict.fromkeys(keys)}
    return np.stack([uniq[k] for k in keys])


def schira_xy_on_pixels(df: pd.DataFrame, rr, cc, *, chunk: int = 150, **xy_kw) -> tuple[np.ndarray, np.ndarray]:
    """``build_schira_xy`` cut to the fit pixels, a few trials at a time (memory): x (n, C, 1, P), y (n, 1, P)."""
    xs, ys = [], []
    for lo in range(0, len(df), chunk):
        x, y = build_schira_xy(df.iloc[lo:lo + chunk].reset_index(drop=True), **xy_kw)
        xs.append(x[:, :, rr, cc][:, :, None])
        ys.append(y[:, rr, cc][:, None])
    return np.concatenate(xs), np.concatenate(ys)


def balanced_trials(df: pd.DataFrame, cap: int, only: list[str] | None = None, seed: int = 0) -> set:
    """Trial ids kept for training: at most ``cap`` random trials per stimulus, drawn evenly from its sessions and
    conditions (contrasts). ``only``: cap just the stimuli whose id contains one of these words, keep the others whole. One draw for the whole run, the same for every readout and fold."""
    d = df.sort_values("trial_global_id").reset_index(drop=True)
    u = pd.Series(np.random.default_rng(seed).random(len(d)))
    g = [d.stimulus_id.astype(str), d.date.astype(str), d.condition.astype(str)]
    d["place"] = (u.groupby(g).rank() - u) / u.groupby(g).transform("size")      # 0-1 within its session and condition
    capped = d.stimulus_id.astype(str).map(lambda s: not only or any(w in s for w in only)).to_numpy(bool)
    return set(d[capped].sort_values("place").groupby("stimulus_id").head(cap).trial_global_id) | set(d[~capped].trial_global_id)


def global_predictions(x: np.ndarray, model, *, chunk: int = 100) -> np.ndarray:
    """Global readout fitted on (n, C, 1, P) features, a few trials at a time (memory) -> (n, P)."""
    return np.concatenate([predict_global_channel_ridge(x[lo:lo + chunk], model)[:, 0]
                           for lo in range(0, len(x), chunk)]).astype(np.float64)


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readout", choices=READOUTS, required=True)
    ap.add_argument("--config", type=Path, default=repo / "configs/schira_encoding/default.yaml")
    ap.add_argument("--model-config", type=Path, required=True)
    ap.add_argument("--feature-layer", required=True)
    ap.add_argument("--heldout", type=Path, default=repo / "experiments/loo_encoding/heldout_non_letters.yaml")
    ap.add_argument("--stimuli", nargs="*", default=None, help="subset of held-out stimulus ids (e.g. a smoke test)")
    ap.add_argument("--loss-roi", default=None, help="default: loss_roi of --config")
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--exclude-sessions", nargs="*", default=None,
                    help="sessions (pairs.date) dropped entirely; default: exclude_sessions of --config")
    ap.add_argument("--exclude-stimuli", nargs="*", default=None,
                    help="stimulus ids or patterns (e.g. 'letter_*') dropped from the data entirely: never trained on")
    ap.add_argument("--max-train-trials", type=int, default=None,
                    help="at most this many random trials per stimulus in training (the test keeps all its trials)")
    ap.add_argument("--cap-only", nargs="+", default=None, metavar="WORD",
                    help="with --max-train-trials: cap only stimuli whose id contains one of these words, e.g. circle point")
    ap.add_argument("--whole-mask", action="store_true",
                    help="flattened / mean_map only: fit on the whole loss_roi, also where the Schira map has no V1 position")
    ap.add_argument("--stimulus-grouping", choices=STIMULUS_GROUPINGS, default=None,
                    help="default: stimulus_grouping of --config. contrast: all grey levels and both polarities of a shape are one stimulus, in the folds, the penalty's validation split and the scores")
    ap.add_argument("--test-group", nargs="*", default=None,
                    help="instead of leave-one-stimulus-out: ONE fold testing on these stimulus ids / patterns (e.g. 'letter_*') and training on every other stimulus left after --exclude-stimuli; the held-out YAML's train_only_sessions are still kept out of the test")
    ap.add_argument("--test-group-sessions", nargs="*", default=None,
                    help="with --test-group: test only on these sessions; the group's other sessions stay in training")
    ap.add_argument("--group-name", default="group", help="fold name for --test-group")
    ap.add_argument("--penalty", choices=("split", "shared-loso"), default="split",
                    help="shared-loso: the same rule for every readout (src/schira_encoding/loso_penalty.py): one penalty for all pixels, chosen by leaving out each training stimulus in turn, MSE on the V1 fit pixels. split: the older rules, chosen on one random 20%% of the training stimuli (one penalty by map r for C+1 and gain, one per pixel by MSE for the others)")
    ap.add_argument("--tie-bins", type=int, default=1,
                    help="local: share channel weights within k×k pixel blocks (each pixel keeps its own features and prediction); 1 = off")
    ap.add_argument("--fact-full-grid", action="store_true", help="factorized: all 13 penalties (default every third)")
    ap.add_argument("--fact-rounds", type=int, nargs=2, default=(1, 2), metavar=("PATH", "REFIT"),
                    help="factorized: ALS rounds per penalty on the path, and for the refit")
    ap.add_argument("--fact-scale-targets", action="store_true",
                    help="factorized: fit on targets divided by their overall s.d. (penalty independent of units)")
    args = ap.parse_args()

    cfg = _yaml(args.config)
    win = _yaml(repo / cfg["window_config"])
    model_cfg = _yaml(args.model_config)
    monkey, anchor, schira_set = str(cfg["monkey"]), str(cfg["anchor_session"]), str(cfg["schira_set"])
    spatial = tuple(int(v) for v in cfg["spatial_size"])
    slug, layer = model_slug(model_cfg), str(args.feature_layer)
    window_id = str(win["window_id"])
    canvas = int(_yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")).get("canvas_size", 210))
    out_root = resolve_output_root(cfg["paths"]["schira_encoding_root"], repo)
    register_root = resolve_output_root(cfg["paths"]["session_register_root"], repo)
    features_root = resolve_data_path(cfg["paths"]["dl_features_stimuli_root"], repo)
    lut = SchiraLUT.load(lut_path(out_root, monkey, schira_set=schira_set, anchor_session=anchor,
                                  spatial_h=spatial[0], spatial_w=spatial[1], canvas_size=canvas,
                                  input_size=int(cfg.get("input_size", 224))))
    gcr = cfg.get("global_channel_ridge") or {}
    # One grid for every readout, wide enough that no readout's choice is held at an edge (the flattened readout,
    # with ~10^5 features per trial, needs penalties far above the config grid's 1e6). folds.csv logs edge hits.
    alphas = np.logspace(-2, 10, 13)
    if args.readout == "factorized" and not args.fact_full_grid:   # run time: every third value (1e-2, 1e1, ..., 1e10)
        alphas = alphas[::3]
    val_fraction, val_seed = float(gcr.get("alpha_val_fraction", 0.2)), int(gcr.get("alpha_val_seed", 17))

    # ---------------------------------------------------------------- trials and folds (as script 20, "stimulus")
    pairs = pd.read_parquet(encoding_pairs_manifest_path(
        resolve_data_path(cfg["paths"]["encoding_pairs_root"], repo), monkey, window_id))
    pairs = attach_stimulus_ids(pairs[pairs.nc_exists & pairs.stimulus_exists].copy())
    excluded_sessions = [str(s) for s in (args.exclude_sessions if args.exclude_sessions is not None
                                          else (cfg.get("exclude_sessions") or []))]
    if excluded_sessions:
        n0 = len(pairs)
        pairs = pairs[~pairs.date.astype(str).isin(excluded_sessions)].copy()
        print(f"Excluded sessions (config exclude_sessions): {excluded_sessions}, {n0 - len(pairs)} trials")
    excluded: list[str] = []
    if args.exclude_stimuli:
        excluded = expand_stimulus_id_patterns(list(args.exclude_stimuli),
                                               available_ids=sorted(pairs.stimulus_id.astype(str).unique()))
        pairs = pairs[~pairs.stimulus_id.astype(str).isin(excluded)].copy()
        print(f"Excluded from the data (never trained on): {excluded}")
    held = load_heldout_config(args.heldout)
    # Held-out ids / patterns are written with ungrouped ids: expand them on those, then map them to their groups.
    grouping = str(args.stimulus_grouping or cfg.get("stimulus_grouping", "none"))
    print(f"Stimulus grouping: {grouping}")

    def to_groups(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(group_stimulus_id(s, grouping) for s in ids))

    available = sorted(pairs.stimulus_id.astype(str).unique())
    heldout_ids = [s for s in expand_stimulus_id_patterns(list(args.stimuli or held.stimulus_ids),
                                                          available_ids=available) if s in set(available)]
    heldout_ids = to_groups(heldout_ids)
    if args.test_group:
        heldout_ids = to_groups(expand_stimulus_id_patterns(list(args.test_group), available_ids=available))
        pairs = attach_stimulus_ids(pairs, grouping)
        is_test = pairs.stimulus_id.astype(str).isin(heldout_ids)
        if args.test_group_sessions:
            is_test &= pairs.date.astype(str).isin(args.test_group_sessions)
        skip = pairs.date.astype(str).isin([str(d) for d in held.train_only_sessions])
        fold_df = pd.concat([pairs[~is_test].assign(loo_split="train"),
                             pairs[is_test & ~skip].assign(loo_split="test")], ignore_index=True)
        n_tr, n_te = int((fold_df.loo_split == "train").sum()), int((fold_df.loo_split == "test").sum())
        folds = [(FoldSpec(protocol="group", fold_id=f"group__{args.group_name}", heldout_stimulus_id=args.group_name,
                           heldout_date=None, heldout_condition=None, n_train=n_tr, n_val=0, n_test=n_te,
                           leakage_ok=not set(fold_df[fold_df.loo_split == "train"].stimulus_id) & set(heldout_ids),
                           notes=f"test {heldout_ids}, minus sessions {sorted(set(pairs[is_test & skip].date))}"),
                  fold_df)]
        print(f"Group split '{args.group_name}': test {heldout_ids} ({n_te} trials; {int((is_test & skip).sum())} "
              f"trials of train-only sessions dropped), train {sorted(set(pairs[~is_test].stimulus_id))} ({n_tr})")
    else:
        folds = strip_train_only_from_protocol_b_test(build_protocol_b_folds(pairs, heldout_ids, grouping=grouping),
                                                      held.train_only_sessions)
        folds = [(replace(spec, protocol="stimulus", fold_id=f"stimulus__{spec.heldout_stimulus_id}"), df)
                 for spec, df in folds]

    # ---------------------------------------------------------------- pixels
    roi_raw = str(args.loss_roi or cfg.get("loss_roi", "noise_ceiling_hull"))
    mode, path = parse_loss_roi_arg(roi_raw)
    roi, _ = resolve_loss_roi(mode=mode, mask_path=path, repo=repo, spatial_size=spatial, disk_radius=50)
    tcache: dict = {}
    t_kw = dict(repo=repo, register_root=register_root, anchor=anchor, monkey=monkey, spatial=spatial, cache=tcache)
    used = pd.concat([df for _, df in folds]).drop_duplicates("trial_global_id")
    finite_all = np.isfinite(registered_targets(used, **t_kw)).all(axis=0)
    if args.penalty == "shared-loso" and args.readout == "factorized":
        raise SystemExit("--penalty shared-loso is not written for factorized")
    if args.whole_mask and args.readout not in ("flattened", "mean_map"):
        raise SystemExit("--whole-mask needs a readout without the Schira map (flattened, mean_map)")
    base = (np.ones(spatial, bool) if args.whole_mask else lut.valid) & (np.asarray(roi, bool) if roi is not None else True)
    kept = balanced_trials(used, args.max_train_trials, args.cap_only) if args.max_train_trials else None
    if kept is not None:
        print(f"Training trials: at most {args.max_train_trials} per stimulus{" with " + "/".join(args.cap_only) if args.cap_only else ""}, {len(kept)} of {len(used)} trials")
    fit_px = base & finite_all
    rr, cc = np.nonzero(fit_px)
    print(f"Pixels: LUT ∩ ROI {int(base.sum())}, finite in all {len(used)} trials -> {int(fit_px.sum())}")

    out_dir = out_root / "readout_comparison" / f"{slug}_{layer}__anchor-{anchor}" / f"{args.readout}__{args.run_tag}"
    if (out_dir / "folds.csv").exists() and not args.overwrite:
        raise SystemExit(f"exists: {out_dir} (use --overwrite)")
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "fit_pixels.npy", fit_px)
    params = dict(readout=args.readout, created_utc=datetime.now(timezone.utc).isoformat(), model_slug=slug,
                  feature_layer=layer, schira_set=schira_set, anchor_session=anchor, window_id=window_id,
                  loss_roi=roi_raw, session_register_root=str(cfg["paths"]["session_register_root"]),
                  heldout=str(args.heldout), heldout_ids=heldout_ids, stimulus_grouping=grouping,
                  excluded_stimuli=excluded,
                  excluded_sessions=excluded_sessions, n_folds=len(folds),
                  n_fit_pixels=int(fit_px.sum()), n_pixels_lut_roi=int(base.sum()),
                  fit_on="train + val trials of each fold", max_train_trials=args.max_train_trials, cap_only=args.cap_only,
                  whole_mask=bool(args.whole_mask),
                  alpha_selection=f"validation stimuli ({val_fraction:g} of training stimuli, seed {val_seed}); "
                                  + ("one alpha, mean trial spatial r" if args.readout in ("global", "global_schirafit", "gain")
                                     else "per pixel, MSE") + "; refit on all training trials",
                  fitting=("alternating least squares (ridge on shared channel weights, least squares per-pixel "
                           "gains, gains rescaled to RMS 1), from g = 1" if args.readout == "gain" else
                           "alternating ridge per pixel (channel vector, spatial map in dual form), equal norms; "
                           f"penalty path largest to smallest, {args.fact_rounds[0]} round(s) per penalty, "
                           f"{args.fact_rounds[1]} rounds refit; grid = "
                           f"{'the full shared grid' if args.fact_full_grid else 'every third value of the shared grid'}; "
                           f"targets {'divided by their s.d.' if args.fact_scale_targets else 'in raw units'}" if
                           args.readout == "factorized" else
                           "global readout, then flattened ridge on its residuals; second penalty per pixel by MSE on "
                           "residuals of a first stage fitted without the validation stimuli, 'no correction' "
                           "(alpha inf) allowed" if args.readout in TWO_STAGE else "closed form"),
                  tie_bins=int(args.tie_bins),
                  penalty_rule=("shared-loso: one penalty for all pixels, leave-one-training-stimulus-out MSE on the V1 fit pixels, same "
                                "for every readout (replaces alpha_selection and the penalty part of fitting)" if args.penalty == "shared-loso" else "split"),
                  feature_scaling="per-feature centring; one s.d. per channel over training trials and positions",
                  alphas=alphas.tolist())
    (out_dir / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))

    xy_kw = dict(repo=repo, out_root=out_root, monkey=monkey, model_slug=slug, feature_layer=layer,
                 schira_set=schira_set, anchor_session=anchor, spatial_size=spatial, register_root=register_root)
    if args.readout in LEARNED_MAP:
        sc = _yaml(repo / cfg.get("stimuli_config", "configs/stimuli/default.yaml")); rd = RenderConfig()
        render_cfg = RenderConfig(canvas_size=canvas, pixels_per_deg=float(sc.get("pixels_per_deg", rd.pixels_per_deg)),
                                  quadrant_extent_deg=float(sc.get("quadrant_extent_deg", rd.quadrant_extent_deg)))
        geometry = load_revised_geometry(repo / cfg["schira_config"], schira_set)
    loso = args.penalty == "shared-loso"
    keys_of = lambda d: (d.date.astype(str) + "|" + d.condition.astype(str)).to_numpy(str)

    def channel_fit(x, y, d):
        """C+1 with its penalty, by the chosen rule. x (n, C, 1, P), y (n, 1, P)."""
        kw = dict(valid=np.ones((1, len(rr)), bool), standardize_features=bool(gcr.get("standardize_features", True)))
        if loso:
            a, _ = choose_global(collapse(x[:, :, 0], y[:, 0], d.stimulus_id.to_numpy(str), keys_of(d)), alphas)
            return fit_global_channel_ridge(x, y, alphas=[a], **kw), None
        return fit_with_alpha_selection(x, y, d.stimulus_id, alphas=alphas, mode="val_stimuli", val_fraction=val_fraction,
                                        seed=val_seed, **kw)

    rows, geo_rows = [], []
    for spec, df in folds:
        t0 = time.time()
        extra_out = {}
        fit_df = df[df.loo_split.isin(["train", "val"])].reset_index(drop=True)
        if kept is not None:
            fit_df = fit_df[fit_df.trial_global_id.isin(kept)].reset_index(drop=True)
        test_df = df[df.loo_split == "test"].reset_index(drop=True)
        val_rows = stimulus_val_rows(fit_df.stimulus_id, val_fraction=val_fraction, seed=val_seed)
        y_te = registered_targets(test_df, **t_kw)[:, rr, cc]
        if args.readout in LEARNED_MAP:
            y_fit = registered_targets(fit_df, **t_kw)[:, rr, cc]
            is_letter = fit_df.stimulus_id.astype(str).str.startswith("letter").to_numpy()
            key = np.where(is_letter, fit_df.stimulus_id.astype(str) + "@" + fit_df.date.astype(str), fit_df.stimulus_id.astype(str))
            examples = [(stimulus_outline(resolve_data_path(fit_df.image_path.iloc[int(np.flatnonzero(key == k)[0])], repo)),
                         y_fit[key == k].mean(0), k.startswith("letter")) for k in np.unique(key) if not k.startswith("point")]
            learned = learn_geometry(geometry, lut, fit_px, examples, render_cfg)
            xy_kw |= dict(lut=learned.lut, features_root=features_root)
            geo_rows.append(dict(fold_id=spec.fold_id, **learned.values, outline_r_before=learned.r_before,
                                 outline_r_after=learned.r_after, n_examples=learned.n_examples))
            pd.DataFrame(geo_rows).to_csv(out_dir / "learned_schira.csv", index=False)
            print(f"  learned Schira: {({k: round(v, 3) for k, v in geo_rows[-1].items() if k != 'fold_id'})}", flush=True)
        if args.readout in ("global", "global_schirafit"):
            x, y = schira_xy_on_pixels(fit_df, rr, cc, **xy_kw)          # a 1 x P "image", as schira_residual
            model, _ = channel_fit(x, y, fit_df)
            y_tr_mean = y[:, 0].mean(0)
            yh_tr_mean = global_predictions(x.mean(0, keepdims=True), model)[0]                     # linear model
            del x, y
            x_te, _ = schira_xy_on_pixels(test_df, rr, cc, **xy_kw)
            yh_te = global_predictions(x_te, model)
            alpha_txt = f"{model.alpha:g}"
            at_edge = float(model.alpha in (alphas[0], alphas[-1]))
        elif args.readout == "local":
            x, y = schira_xy_on_pixels(fit_df, rr, cc, **xy_kw)          # fit pixels only: a third of the memory
            x, y = x[:, :, 0], y[:, 0]
            model = (fit_local_shared(collapse(x, y, fit_df.stimulus_id.to_numpy(str), keys_of(fit_df)), alphas) if loso else
                     fit_local_tied(x, y, val_rows, alphas, tie_groups(rr, cc, args.tie_bins)) if args.tie_bins > 1
                     else fit_local(x, y, val_rows, alphas))
            y_tr_mean, yh_tr_mean = y.mean(0), predict_local(x.mean(0, keepdims=True), model)[0]
            del x, y
            x_te, _ = schira_xy_on_pixels(test_df, rr, cc, **xy_kw)
            yh_te = predict_local(x_te[:, :, 0], model)
            alpha_txt = f"median {np.median(model.alpha):g}"
            at_edge = float(np.isin(model.alpha, alphas[[0, -1]]).mean())
        elif args.readout == "gain":
            x, y = schira_xy_on_pixels(fit_df, rr, cc, **xy_kw)          # fit pixels only: a third of the memory
            x, y = x[:, :, 0], y[:, 0]
            model = (fit_gain_shared(collapse(x, y, fit_df.stimulus_id.to_numpy(str), keys_of(fit_df)), alphas) if loso
                     else fit_gain(x, y, val_rows, alphas))
            y_tr_mean, yh_tr_mean = y.mean(0), predict_gain(x.mean(0, keepdims=True), model)[0]
            del x, y
            x_te, _ = schira_xy_on_pixels(test_df, rr, cc, **xy_kw)
            yh_te = predict_gain(x_te[:, :, 0], model)
            alpha_txt = f"{model.alpha:g}"
            at_edge = float(model.alpha in (alphas[0], alphas[-1]))
        elif args.readout in TWO_STAGE:
            # stage 1: the global readout, exactly as --readout global, plus the same fit without the validation rows
            # (only the fit pixels are kept, as a 1 x P "image": same samples in the same order, far less memory)
            x, y = schira_xy_on_pixels(fit_df, rr, cc, **xy_kw)
            px1 = np.ones((1, len(rr)), bool)
            std = bool(gcr.get("standardize_features", True))
            base, _ = channel_fit(x, y, fit_df)
            base_sel = fit_global_channel_ridge(x[~val_rows], y[~val_rows], valid=px1, alphas=[base.alpha],
                                                standardize_features=std)
            y = y[:, 0].astype(np.float64)
            b_all, b_sel = global_predictions(x, base), global_predictions(x, base_sel)
            stim = fit_df.stimulus_id.to_numpy(str)
            without = channel_ridge_residuals_without(x, y, stim, base) if loso else None
            del x
            x_te, _ = schira_xy_on_pixels(test_df, rr, cc, **xy_kw)
            b_te = global_predictions(x_te, base)
            del x_te
            # stage 2: flattened ridge on the residuals
            x = flat_features(fit_df, features_root=features_root, monkey=monkey, slug=slug, layer=layer)
            n_ch = int(np.load(stimulus_map_path(features_root, monkey, slug, layer, str(fit_df.date.iloc[0]),
                                                 str(fit_df.condition.iloc[0])), mmap_mode="r").shape[0])
            model = (fit_flat(x, y - b_all, val_rows, alphas, n_channels=n_ch, y_select=y - b_sel, allow_zero=True)
                     if without is None else fit_flat_shared(x, y - b_all, stim, alphas, n_channels=n_ch, y_without=without))
            del without
            y_tr_mean = y.mean(0)
            yh_tr_mean = b_all.mean(0) + model.intercept               # residual features are centred
            del x, y
            yh_te = b_te + predict_flat(flat_features(test_df, features_root=features_root, monkey=monkey, slug=slug,
                                                      layer=layer), model)
            extra_out = dict(yhat_base=b_te.astype(np.float32),
                             yhat_base_train_mean=b_all.mean(0).astype(np.float32),
                             alpha_residual=model.alpha.astype(np.float64))
            no_corr = float(np.isinf(model.alpha).mean())
            alpha_txt = f"base {base.alpha:g}; residual median {np.median(model.alpha):g}; none {no_corr:.2f}"
            at_edge = float((model.alpha == alphas[0]).mean())         # the upper edge leads into "no correction"
        elif args.readout == "mean_map":
            y = registered_targets(fit_df, **t_kw)[:, rr, cc]
            yh_te = np.repeat(y.mean(0, keepdims=True), len(test_df), axis=0)
            y_tr_mean = yh_tr_mean = y.mean(0)
            del y
            model, alpha_txt, at_edge = None, "-", 0.0
        else:                                                           # flattened / factorized: raw CNN maps
            x = flat_features(fit_df, features_root=features_root, monkey=monkey, slug=slug, layer=layer)
            y = registered_targets(fit_df, **t_kw)[:, rr, cc]
            n_ch = int(np.load(stimulus_map_path(features_root, monkey, slug, layer, str(fit_df.date.iloc[0]),
                                                 str(fit_df.condition.iloc[0])), mmap_mode="r").shape[0])
            fit_fn, pred_fn = ((fit_flat, predict_flat) if args.readout == "flattened"
                               else (fit_factorized, predict_factorized))
            extra = {} if args.readout == "flattened" else dict(
                n_iter_path=args.fact_rounds[0], n_iter_refit=args.fact_rounds[1],
                scale_targets=args.fact_scale_targets)
            model = (fit_flat_shared(x, y, fit_df.stimulus_id.to_numpy(str), alphas, n_channels=n_ch,
                                     score_pixels=lut.valid[rr, cc])
                     if args.readout == "flattened" and loso
                     else fit_fn(x, y, val_rows, alphas, n_channels=n_ch, **extra))
            # features are centred on the training trials, so the mean training prediction is the intercept
            y_tr_mean, yh_tr_mean = y.mean(0), np.asarray(model.intercept)
            del x, y
            yh_te = pred_fn(flat_features(test_df, features_root=features_root, monkey=monkey, slug=slug,
                                          layer=layer), model)
            alpha_txt = f"median {np.median(model.alpha):g}"
            at_edge = float(np.isin(model.alpha, alphas[[0, -1]]).mean())
        shared = model if args.readout in ("global", "global_schirafit", "gain") else base if args.readout in TWO_STAGE else None
        if shared is not None:                      # shared channel weights, for the model figures
            is_gain = args.readout == "gain"
            (out_dir / "weights").mkdir(exist_ok=True)
            np.savez_compressed(out_dir / "weights" / f"{spec.fold_id}.npz", alpha=shared.alpha,
                                w=shared.w if is_gain else shared.weights,
                                intercept=shared.intercept,
                                feature_mean=shared.mu if is_gain else shared.feature_mean,
                                feature_scale=shared.sd if is_gain else shared.feature_scale,
                                **(dict(gain=shared.gain) if is_gain else {}))
        del model
        np.savez_compressed(out_dir / "predictions" / f"{spec.fold_id}.npz",
                            y=y_te.astype(np.float32), yhat=np.asarray(yh_te, np.float32),
                            stimulus_id=np.asarray(test_df.stimulus_id, dtype=str),
                            stimulus_variant=np.asarray(test_df.get("stimulus_variant", test_df.stimulus_id), dtype=str),
                            trial_global_id=np.asarray(test_df.trial_global_id, dtype=np.int64),
                            date=np.asarray(test_df.date, dtype=str), condition=np.asarray(test_df.condition, dtype=str),
                            # per-pixel means over this fold's training trials: measured, and the model's prediction
                            y_train_mean=np.asarray(y_tr_mean, np.float32),
                            yhat_train_mean=np.asarray(yh_tr_mean, np.float32), **extra_out)
        rows.append(dict(fold_id=spec.fold_id, heldout_stimulus_id=spec.heldout_stimulus_id, n_fit=len(fit_df),
                         n_val_rows=int(val_rows.sum()), n_test=len(test_df), alpha=alpha_txt,
                         frac_alpha_at_grid_edge=round(at_edge, 3),
                         seconds=round(time.time() - t0, 1)))
        print(f"{spec.fold_id}: fit {len(fit_df)} test {len(test_df)} alpha {alpha_txt} "
              f"({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / "folds.csv", index=False)
    report_run(out_dir)


if __name__ == "__main__":
    main()
