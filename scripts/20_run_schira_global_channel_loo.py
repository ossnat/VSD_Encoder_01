#!/usr/bin/env python3
"""Schira global-channel-ridge LOO (Protocol B shapes / non-letters).

Same geometry as local ridge (LUT pull-warp, session→anchor Y, NC hull),
but one shared weight per CNN channel::

    Y ≈ Σ_c w_c · X^warped_c + b

Example::

    scripts/py scripts/20_run_schira_global_channel_loo.py \\
      --model-config configs/models/vgg16.yaml \\
      --feature-layer block1_prepool \\
      --protocol stimulus \\
      --heldout experiments/loo_encoding/heldout_non_letters.yaml
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.DL_features.schema import model_slug
from src.encoding.schema import encoding_pairs_manifest_path
from src.evaluation.loss_roi import parse_loss_roi_arg, resolve_loss_roi
from src.evaluation.mask import masked_pearson_r
from src.loo.folds import (
    build_leave_location_out_folds,
    build_protocol_a_folds,
    build_protocol_b_folds,
    build_protocol_c_folds,
    expand_stimulus_id_patterns,
    filter_folds_excluding_train_only_dates,
    load_heldout_config,
    strip_train_only_from_protocol_b_test,
)
from src.paths import project_root, resolve_data_path
from src.plotting_colormaps import register_mapgeog
from src.schira_encoding.global_channel_model import (
    fit_with_alpha_selection,
    predict_global_channel_ridge,
)
from src.schira_encoding.io import (
    build_schira_xy,
    resolve_output_root,
)
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.report import make_run_report
from src.schira_encoding.schema import global_channel_ridge_loo_dir, lut_path
from src.stimuli.identity import attach_stimulus_ids

HELDOUT_DEFAULT = Path("experiments/loo_encoding/heldout_non_letters.yaml")


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    repo = project_root()
    register_mapgeog()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=repo / "configs/schira_encoding/default.yaml",
    )
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--window-config", type=Path, default=None)
    p.add_argument("--feature-layer", type=str, default=None)
    p.add_argument("--protocol", choices=["stimulus", "location", "A", "B", "C"], default="stimulus",
                   help="stimulus = leave-stimulus-out (old B); location = leave-location-out; A/C: old runs only")
    p.add_argument("--heldout", type=Path, default=repo / HELDOUT_DEFAULT)
    p.add_argument("--date-prefix", type=str, default=None)
    p.add_argument("--stimuli", type=str, nargs="*", default=None)
    p.add_argument("--loss-roi", type=str, default=None)
    p.add_argument("--run-tag", type=str, default=None)
    p.add_argument("--all-sessions", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = _load_yaml(args.config)
    win_path = args.window_config
    if win_path is None:
        win_path = repo / str(
            cfg.get("window_config", "configs/windows/evoked_35_46.yaml")
        )
    win = _load_yaml(win_path)
    model_cfg = _load_yaml(args.model_config)
    merged = {**cfg, **{k: v for k, v in win.items() if k != "paths"}}
    merged["paths"] = {**(win.get("paths") or {}), **(cfg.get("paths") or {})}

    monkey = str(merged["monkey"])
    schira_set = str(merged["schira_set"])
    anchor = str(merged["anchor_session"])
    spatial = tuple(int(x) for x in merged["spatial_size"])
    input_size = int(merged.get("input_size", model_cfg.get("input_size", 224)))
    layer = str(args.feature_layer or model_cfg.get("feature_layer", "block1_prepool"))
    slug = model_slug(model_cfg)
    protocol = {"b": "stimulus"}.get(str(args.protocol).lower(), str(args.protocol))
    protocol = protocol if protocol in {"stimulus", "location"} else protocol.upper()

    stimuli_cfg = _load_yaml(
        repo / str(merged.get("stimuli_config", "configs/stimuli/default.yaml"))
    )
    canvas = int(stimuli_cfg.get("canvas_size", 210))

    out_root = resolve_output_root(merged["paths"]["schira_encoding_root"], repo)
    lut = SchiraLUT.load(
        lut_path(
            out_root,
            monkey,
            schira_set=schira_set,
            anchor_session=anchor,
            spatial_h=spatial[0],
            spatial_w=spatial[1],
            canvas_size=canvas,
            input_size=input_size,
        )
    )
    register_root = resolve_output_root(
        merged["paths"]["session_register_root"], repo
    )

    pairs_root = resolve_data_path(merged["paths"]["encoding_pairs_root"], repo)
    start = int(merged["start_frame"])
    end = int(merged["end_frame"])
    window_id = merged.get("window_id") or f"win_{start:04d}_{end:04d}"
    pairs = pd.read_parquet(
        encoding_pairs_manifest_path(pairs_root, monkey, window_id)
    )
    pairs = pairs[pairs["nc_exists"] & pairs["stimulus_exists"]].copy()
    if args.date_prefix:
        pairs = pairs[
            pairs["date"].astype(str).str.startswith(str(args.date_prefix))
        ].copy()
    if pairs.empty:
        raise RuntimeError("No pairs left after filters")

    pairs = attach_stimulus_ids(pairs)
    held_cfg = load_heldout_config(args.heldout)
    patterns = list(args.stimuli) if args.stimuli else list(held_cfg.stimulus_ids)
    available = sorted(pairs["stimulus_id"].astype(str).unique())
    heldout_ids = expand_stimulus_id_patterns(patterns, available_ids=available)
    heldout_ids = [s for s in heldout_ids if s in set(available)]
    if not heldout_ids:
        raise RuntimeError(f"No held-out stimulus_ids in pairs. available={available}")

    if protocol == "location":
        folds = build_leave_location_out_folds(pairs, heldout_ids)
        folds = filter_folds_excluding_train_only_dates(folds, held_cfg.train_only_sessions)
    elif protocol == "A":
        folds = build_protocol_a_folds(pairs, heldout_ids)
        folds = filter_folds_excluding_train_only_dates(
            folds, held_cfg.train_only_sessions
        )
    elif protocol == "stimulus":
        folds = build_protocol_b_folds(pairs, heldout_ids)
        folds = strip_train_only_from_protocol_b_test(
            folds, held_cfg.train_only_sessions
        )
        folds = [(replace(spec, protocol="stimulus", fold_id=f"stimulus__{spec.heldout_stimulus_id}"), df)
                 for spec, df in folds]
    else:
        folds = build_protocol_c_folds(
            pairs, heldout_ids, all_sessions=bool(args.all_sessions)
        )
        folds = filter_folds_excluding_train_only_dates(
            folds, held_cfg.train_only_sessions
        )
    if not folds:
        raise RuntimeError("No folds left after train-only session filtering")

    loss_roi_raw = str(
        args.loss_roi
        if args.loss_roi is not None
        else merged.get("loss_roi", "noise_ceiling_hull")
    )
    loss_mode, loss_path = parse_loss_roi_arg(loss_roi_raw)
    train_roi, train_meta = resolve_loss_roi(
        mode=loss_mode,
        mask_path=loss_path,
        repo=repo,
        spatial_size=spatial,
        disk_radius=50,
    )
    fit_mask = lut.valid.copy()
    if train_roi is not None:
        fit_mask &= np.asarray(train_roi, dtype=bool)

    out_dir = global_channel_ridge_loo_dir(
        out_root,
        monkey,
        window_id,
        slug,
        layer,
        schira_set=schira_set,
        anchor_session=anchor,
        protocol=protocol,
        loss_roi=loss_roi_raw,
        date_prefix=args.date_prefix,
        run_tag=args.run_tag,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Folds: {len(folds)}  out={out_dir}")
    print(f"Held-out ids: {heldout_ids}")
    print(f"Fit pixels: {int(fit_mask.sum())} (LUT.valid ∩ loss-roi={loss_roi_raw})")

    if args.dry_run:
        for spec, _fold_df in folds:
            print(
                f"  {spec.fold_id}: train={spec.n_train} val={spec.n_val} "
                f"test={spec.n_test} leakage_ok={spec.leakage_ok}"
            )
        return

    ridge_cfg = merged.get("ridge") or {}
    gcr_cfg = merged.get("global_channel_ridge") or {}
    alphas = np.asarray(
        gcr_cfg.get("alphas")
        or ridge_cfg.get(
            "alphas",
            [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0],
        ),
        dtype=np.float64,
    )
    standardize = bool(
        gcr_cfg.get(
            "standardize_features",
            ridge_cfg.get("standardize_features", True),
        )
    )

    alpha_sel = dict(
        mode=str(gcr_cfg.get("alpha_selection", "val_stimuli")),
        val_fraction=float(gcr_cfg.get("alpha_val_fraction", 0.2)),
        seed=int(gcr_cfg.get("alpha_val_seed", 17)),
    )

    summary_rows: list[dict] = []
    for spec, fold_df in folds:
        fold_file = out_dir / "folds" / f"{spec.fold_id}.joblib"     # model + metrics + fold trials, no images
        if fold_file.is_file() and not args.overwrite:
            print(f"skip existing {spec.fold_id}")
            summary_rows.append(joblib.load(fold_file)["metrics"])
            continue

        train_df = fold_df[fold_df["loo_split"] == "train"].copy()
        val_df = fold_df[fold_df["loo_split"] == "val"].copy()
        test_df = fold_df[fold_df["loo_split"] == "test"].copy()
        print(
            f"\n=== {spec.fold_id}  train={len(train_df)} "
            f"val={len(val_df)} test={len(test_df)} ===",
            flush=True,
        )

        xy_kwargs = dict(
            repo=repo,
            out_root=out_root,
            monkey=monkey,
            model_slug=slug,
            feature_layer=layer,
            schira_set=schira_set,
            anchor_session=anchor,
            spatial_size=spatial,
            register_root=register_root,
        )
        # Alpha is chosen on held-out training stimuli (not on the test stimulus), then the model is refit on all
        # train + val trials of the fold.
        fit_df = pd.concat([train_df, val_df], ignore_index=True)
        x_train, y_train = build_schira_xy(fit_df, **xy_kwargs)
        result, alpha_info = fit_with_alpha_selection(
            x_train, y_train, fit_df["stimulus_id"],
            valid=fit_mask, alphas=alphas, standardize_features=standardize, **alpha_sel,
        )
        del x_train, y_train
        print(f"  alpha={result.alpha:g} ({alpha_info['alpha_selection']})", flush=True)

        metrics: dict = {
            "fold_id": spec.fold_id,
            "protocol": protocol,
            "readout": "global_channel_ridge",
            "heldout_stimulus_id": spec.heldout_stimulus_id,
            "heldout_date": spec.heldout_date,
            "heldout_condition": spec.heldout_condition,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_fit_pixels": int(result.valid.sum()),
            "n_samples": int(result.n_samples),
            "alpha": float(result.alpha),
            **alpha_info,
            "intercept": float(result.intercept),
            "leakage_ok": bool(spec.leakage_ok),
            "notes": spec.notes,
            "date_prefix": args.date_prefix,
            "loss_roi": loss_roi_raw,
            "train_mask_meta": train_meta,
            "model_slug": slug,
            "feature_layer": layer,
            "standardize_features": standardize,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

        for split_name, split_df in (
            ("train", fit_df),
            ("test", test_df),
        ):
            if split_df.empty:
                continue
            x_s, y_s = build_schira_xy(split_df, **xy_kwargs)
            y_hat = predict_global_channel_ridge(x_s, result)
            rs = [
                masked_pearson_r(y_s[i], y_hat[i], result.valid)
                for i in range(y_s.shape[0])
            ]
            metrics[f"r_mean_{split_name}_masked"] = float(np.nanmean(rs))
            metrics[f"r_median_{split_name}_masked"] = float(np.nanmedian(rs))
            print(
                f"  r ({split_name}): mean={np.nanmean(rs):.3f} "
                f"median={np.nanmedian(rs):.3f}",
                flush=True,
            )

        fold_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": result, "metrics": metrics, "pairs": fold_df}, fold_file, compress=3)
        summary_rows.append(metrics)

    summary_csv = out_dir / "loo_summary.csv"
    if summary_rows:
        keys = sorted({k for row in summary_rows for k in row.keys()})
        with summary_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in summary_rows:
                w.writerow(row)
        print(f"\nWrote {summary_csv}")
        show = pd.DataFrame(summary_rows)
        cols = [
            c
            for c in (
                "fold_id",
                "heldout_stimulus_id",
                "n_train",
                "n_test",
                "r_mean_test_masked",
                "r_median_test_masked",
                "alpha",
            )
            if c in show.columns
        ]
        print(show[cols].to_string(index=False))

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "readout": "global_channel_ridge",
        "protocol": protocol,
        "date_prefix": args.date_prefix,
        "run_tag": args.run_tag,
        "heldout_ids": heldout_ids,
        "train_only_sessions": list(held_cfg.train_only_sessions),
        "n_folds": len(folds),
        "loss_roi": loss_roi_raw,
        "window_id": window_id,
        "model_slug": slug,
        "feature_layer": layer,
        "schira_set": schira_set,
        "anchor_session": anchor,
        "monkey": monkey,
        "heldout_config": str(args.heldout),
        "standardize_features": standardize,
    }
    (out_dir / "params.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    folds_index = {
        "n_folds": len(summary_rows),
        "folds": [
            {
                "fold_id": row.get("fold_id"),
                "heldout_stimulus_id": row.get("heldout_stimulus_id"),
                "n_train": row.get("n_train"),
                "n_test": row.get("n_test"),
                "r_mean_test_masked": row.get("r_mean_test_masked"),
            }
            for row in summary_rows
        ],
    }
    (out_dir / "folds_index.yaml").write_text(
        yaml.safe_dump(folds_index, sort_keys=False)
    )
    print(f"Wrote {out_dir / 'params.yaml'}")
    print(f"Wrote {out_dir / 'folds_index.yaml'}")
    make_run_report(out_dir, args.config if args.config.is_absolute() else repo / args.config, repo)


if __name__ == "__main__":
    main()
