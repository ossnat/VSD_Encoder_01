#!/usr/bin/env python3
"""Register every session onto a target session using raw blank trials (un-normalized vessel images).

For each session with a raw blank file (``raw_dir``), fit the transform ladder (translation → rigid → similarity →
affine) from that session's vessel image onto the target's, and write:

    {output_dir}/{monkey}__{target}__{session}/transform__{type}.yaml   one per fitted type
    {output_dir}/{monkey}__{target}__{session}/transform.yaml           = ``selected_type``
    {output_dir}/summary.csv                                            all checks below, one row per pair × type
    {output_dir}/qc_to_target.png                                       before / after overlays per session
    {output_dir}/evaluation.csv                                         fair comparison of the methods (below)
    {output_dir}/eval_methods.png                                       the same, as a figure

Checks in ``summary.csv`` (column ``kind``):

* ``to_target``  session → target.
* ``self``       second blank trial → first blank trial of the same session (should be the identity).
* ``same_day``   session → another session of the same day, fitted directly (Joanna's assumption: the camera did
                 not move within a day, so this should be close to the identity).
* ``via_target`` same-day pair through the target: ``T(b→target)⁻¹ ∘ T(a→target)``, compared with the direct fit
                 (column ``mean_diff_px``: how far the two disagree; a consistency check of the registration).
* ``heldout_trial`` (with ``fit_trials: first``) each further blank trial of a session, fitted onto the target
                 on its own and compared with the session's transform (``mean_diff_px``); for the target itself the
                 fit transform is the identity. ``ncc_with_fit_transform``: the held-out trial scored with the
                 session's transform.
* ``via_chain``  (with ``fallback_via``) script 14 onto the via session, then the raw-blank fit via → target, against
                 the direct raw-blank fit (``mean_diff_px``): the error of the chain used for sessions with no blank.
* ``vs_h5``      the current transform (vessel landmarks on the processed H5 frames, script 14) compared with the
                 raw-blank fit of the same type family (``mean_diff_px``), when both share the target.

``mean_disp_px`` / ``max_disp_px``: how far the transform moves the pixels of the fit mask.
``extra_vs_lower_px``: mean distance between this type's and the next-lower type's mapping over the mask, i.e. what
the extra parameters change.

``evaluation.csv`` compares the methods (each fitted type on the disk; ``traced_rigid`` = script 14's vessel tracing
run on the raw images; and the current script-14 rigid on the H5 frames, ``script14_rigid``) with
measures that do not automatically favour more parameters (see ``src/session_register/raw_eval.py``):
``ncc_heldout`` (fit on 3 quadrants of the disk, score on the 4th), ``resid_px_median`` (misalignment left in the
held-out quadrant, patch by patch, in px) and ``landmark_err_px`` (hand-marked vessel branch points, when
``landmarks_file`` exists). ``kind = same_day`` rows are pairs recorded on the same day: the floor of each measure.

Example::

    scripts/py scripts/14b_register_raw_blanks.py --config experiments/session_register/configs/raw_blank.yaml
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.paths import project_root, resolve_data_path
from src.session_register.matrix_transform import TRANSFORM_TYPES, MatrixTransform
from src.session_register.raw_blank import disk_mask, flatten_vessels, index_raw_blanks, session_image
from src.session_register.raw_eval import as_matrix, evaluate_heldout, landmark_errors, load_landmarks
from src.session_register.raw_fit import register, score
from src.session_register.raw_trace import trace_session, traced_transform
from src.session_register.transform import SessionTransform


def _path(s: str, repo: Path, target: str) -> Path:
    return resolve_data_path(str(s).replace("{target}", target), repo)


def _mean_diff(t1, t2, mask: np.ndarray) -> float:
    """Mean distance between where two transforms send the mask pixels."""
    rr, cc = np.nonzero(mask)
    r1, c1 = t1.apply_to_points(rr.astype(float), cc.astype(float))
    r2, c2 = t2.apply_to_points(rr.astype(float), cc.astype(float))
    return float(np.mean(np.hypot(r1 - r2, c1 - c2)))


def _rows(pair: str, kind: str, fits: dict, fixed, moving, mask) -> list[dict]:
    ident, _ = score(fixed, moving, mask, MatrixTransform.identity(fixed.shape))
    rows, lower = [], None
    for kind_t, fr in fits.items():
        d = fr.transform.displacement_px(mask)
        row = {"pair": pair, "kind": kind, "type": kind_t, "ncc_identity": round(ident, 4), "ncc": round(fr.ncc, 4),
               "n_px": fr.n_pixels, "mean_disp_px": round(float(d.mean()), 3), "max_disp_px": round(float(d.max()), 3),
               **{k: round(v, 4) for k, v in fr.transform.summary().items()},
               "extra_vs_lower_px": round(_mean_diff(fr.transform, lower, mask), 3) if lower is not None else np.nan}
        rows.append(row)
        lower = fr.transform
    return rows


def _overlay(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fixed in green, moving in magenta: grey where they agree."""
    def norm(x):
        lo, hi = np.nanpercentile(x[mask], [2, 98])
        return np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1)
    f, m = norm(fixed), norm(moving)
    rgb = np.stack([m, f, m], axis=-1)
    rgb[~mask] *= 0.35
    return rgb


def _load_h5(h5_root: Path, monkey: str, target: str, session: str):
    """The current script-14 transform of ``session`` onto ``target`` as a matrix (None if missing)."""
    if session == target:
        return MatrixTransform.identity()
    p = h5_root / f"{monkey}__{target}__{session}" / "transform.yaml"
    return as_matrix(SessionTransform.load_yaml(p)[0]) if p.is_file() else None


def _evaluate(cfg, repo, out_dir, target, monkey, img, mask, types, fit_kw, to_target, by_day, h5_root, *,
              figures: bool, blanks: dict) -> None:
    traced = {}
    if cfg.get("trace_config"):
        traced = {s: trace_session(s, trials, repo / cfg["trace_config"], flat_sigma_px=float(cfg["trace_flat_sigma_px"]),
                                   smooth_sigma_px=float(cfg["smooth_sigma_px"]), n_chunks=int(cfg["trace_n_chunks"]),
                                   frames=tuple(cfg["frames"]), repo=repo)
                  for s, trials in blanks.items()}
        print("traced stations: " + ", ".join(f"{s} ({len(t.landmarks)})" for s, t in traced.items()))
        if figures:
            _plot_traced(traced, out_dir / "traced_landmarks.png")
    landmarks = load_landmarks(resolve_data_path(cfg["landmarks_file"], repo) if cfg.get("landmarks_file") else None)
    print(f"landmarks: {', '.join(f'{s} ({len(p)})' for s, p in landmarks.items()) or 'none marked yet'}")
    pairs = [("to_target", s, target) for s in to_target]
    for sessions in by_day.values():
        pairs += [("same_day", a, b) for a, b in itertools.combinations(sorted(sessions), 2)]
    rows = []
    for kind, mov, fix in pairs:
        full = to_target[mov] if kind == "to_target" else register(img[fix], img[mov], mask, **fit_kw)
        old = {}
        h5_mov, h5_fix = _load_h5(h5_root, monkey, target, mov), _load_h5(h5_root, monkey, target, fix)
        if h5_mov is not None and h5_fix is not None:
            old["script14_rigid"] = h5_fix.invert().compose(h5_mov)
        if mov in traced and fix in traced:
            t = traced_transform(traced[mov], traced[fix])
            if t is not None:
                old["traced_rigid"] = t
        ev = evaluate_heldout(img[fix], img[mov], mask, fixed_transforms=old, **fit_kw)
        transforms = {**{k: fr.transform for k, fr in full.items()}, **old}
        for name, e in ev.items():
            lm = landmark_errors(transforms[name], landmarks.get(mov, {}), landmarks.get(fix, {}))
            rows.append({"pair": f"{mov}->{fix}", "kind": kind, "method": name,
                         "n_params": {"translation": 2, "rigid": 3, "similarity": 4, "affine": 6}.get(name, 3),
                         "ncc_fit": round(full[name].ncc if name in full else score(img[fix], img[mov], mask,
                                                                                     transforms[name])[0], 4),
                         "ncc_heldout": round(e.ncc_heldout, 4), "resid_px_median": round(e.resid_px_median, 3),
                         "resid_px_p90": round(e.resid_px_p90, 3), "n_patches": e.n_patches,
                         "n_patches_failed": e.n_failed, "frac_failed": round(e.n_failed / max(e.n_patches, 1), 3),
                         "landmark_err_px": round(float(lm.mean()), 3) if lm.size else np.nan,
                         "landmark_err_max_px": round(float(lm.max()), 3) if lm.size else np.nan,
                         "n_landmarks": int(lm.size)})
        print(f"eval {kind} {mov}->{fix}: " + "  ".join(
            f"{k} {e.ncc_heldout:.3f}/{e.resid_px_median:.2f}px" for k, e in ev.items()))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "evaluation.csv", index=False)
    print(f"Wrote {out_dir / 'evaluation.csv'} ({len(table)} rows)")
    print(table.groupby(["kind", "method"], sort=False)[["ncc_fit", "ncc_heldout", "resid_px_median",
                                                          "frac_failed", "landmark_err_px"]].median().round(3).to_string())
    if figures:
        _plot_eval(table, out_dir / "eval_methods.png", target)


def _plot_traced(traced: dict, path: Path) -> None:
    """Script-14 tracing on the raw images: the traced vessels (yellow) and the labelled stations (red)."""
    n = len(traced)
    ncol = min(5, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 3.0 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (s, t) in zip(axes.ravel(), traced.items()):
        lo, hi = np.percentile(t.image, [2, 98])
        ax.imshow(t.image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(t.roi, [0.5], colors="#5ac8fa", linewidths=0.6)
        r, c = np.nonzero(t.ridge_mask)
        ax.plot(c, r, ".", color="#ffd60a", ms=1)
        for (y, x), (cv, k) in zip(t.landmarks, t.ids):
            ax.plot(x, y, "+", color="#ff3b30", ms=7, mew=1.3)
            lab = ('U', 'L')[int(cv)] if cv >= 0 else 'F'
            ax.text(x + 1, y - 1.5, f'{lab}{k}', color='#ff3b30', fontsize=7)
        ax.set_title(f"{s}: {len(t.landmarks)} stations", fontsize=8)
    fig.suptitle("Script-14 vessel tracing on raw blank images (U = upper vessel, L = lower; stations matched by label)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Wrote {path}")


def _plot_eval(table: pd.DataFrame, path: Path, target: str) -> None:
    names = {"translation": "disk\ntranslation", "rigid": "disk\nrigid", "similarity": "disk\nsimilarity",
             "affine": "disk\naffine", "traced_rigid": "vessel trace\nrigid (raw)",
             "script14_rigid": "current: trace\nrigid (H5)"}
    methods = [m for m in names if m in set(table["method"])]
    labels = [names[m] for m in methods]
    metrics = [("ncc_heldout", "held-out NCC (higher = better)"),
               ("resid_px_median", "residual shift, held out (px, lower = better)\nfailed patch = 4 px")]
    if table["landmark_err_px"].notna().any():
        metrics.append(("landmark_err_px", "landmark error (px, lower = better)"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 4.0), squeeze=False)
    x = np.arange(len(methods))
    style = {"to_target": dict(color="#2a6fb0", lw=1.0, alpha=0.55, label=f"session → {target}"),
             "same_day": dict(color="#8c8c8c", lw=1.0, alpha=0.8, ls="--", label="same-day pair (floor)")}
    for ax, (col, title) in zip(axes[0], metrics):
        for kind, st in style.items():
            sub = table[table["kind"] == kind]
            first = True
            for _, g in sub.groupby("pair"):
                y = g.set_index("method")[col].reindex(methods).to_numpy(float)
                ax.plot(x, y, marker="o", ms=3.5, **{**st, "label": st["label"] if first else None})
                first = False
            if kind == "to_target" and len(sub):
                med = sub.groupby("method")[col].median().reindex(methods)
                ax.plot(x, med.to_numpy(float), marker="D", ms=7, color="#0d2b4a", lw=0, label="median over sessions")
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"Registration methods compared on raw blank vessels (target {target})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    ap.add_argument("--target", default=None, help="override target_session")
    ap.add_argument("--types", nargs="+", default=None, choices=TRANSFORM_TYPES, help="override transform_types")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-eval", action="store_true", help="skip the held-out / pixel-error comparison")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    target = str(args.target or cfg["target_session"])
    types = list(args.types or cfg["transform_types"])
    selected = str(cfg["selected_type"])
    if selected not in types:
        raise SystemExit(f"selected_type {selected!r} is not among the fitted types {types}")
    monkey = str(cfg["monkey"])
    out_dir = _path(cfg["output_dir"], repo, target)
    out_dir.mkdir(parents=True, exist_ok=True)

    blanks = index_raw_blanks(resolve_data_path(cfg["raw_dir"], repo), frames=tuple(cfg["frames"]),
                              year=str(cfg["year"]))
    print("raw blank trials per session: " + ", ".join(f"{s} ({len(v)})" for s, v in blanks.items()))
    if target not in blanks:
        raise SystemExit(f"No raw blank file for the target session {target} in {cfg['raw_dir']}")

    prep = dict(flat_sigma_px=float(cfg["flat_sigma_px"]), smooth_sigma_px=float(cfg["smooth_sigma_px"]))
    # fit_trials: all = mean over all blank trials; first = the first trial only (lowest id), the others held out
    fit_on = str(cfg.get("fit_trials", "all"))
    if fit_on not in ("all", "first"):
        raise SystemExit(f"fit_trials must be 'all' or 'first', got {fit_on!r}")
    fit_trials = {s: (v[:1] if fit_on == "first" else v) for s, v in blanks.items()}
    img = {s: flatten_vessels(session_image(fit_trials[s]), **prep) for s, v in blanks.items()}
    center = cfg.get("mask_center_rc")
    mask = disk_mask(img[target].shape, radius_px=float(cfg["mask_radius_px"]),
                     center_rc=tuple(center) if center else None)
    fit_kw = dict(types=types, max_rotation_deg=float(cfg["max_rotation_deg"]),
                  step_deg=float(cfg["rotation_step_deg"]))

    rows: list[dict] = []
    to_target: dict[str, dict] = {}
    for s in blanks:
        if s == target:
            continue
        fits = register(img[target], img[s], mask, **fit_kw)
        to_target[s] = fits
        pair_dir = out_dir / f"{monkey}__{target}__{s}"
        meta = {"fixed_session": target, "moving_session": s, "monkey": monkey, "source": "raw blank trials",
                "trials_fixed": [t.trial_id for t in fit_trials[target]],
                "trials_moving": [t.trial_id for t in fit_trials[s]],
                "frames": list(cfg["frames"]), **prep, "mask_radius_px": float(cfg["mask_radius_px"])}
        for kind_t, fr in fits.items():
            fr.transform.save_yaml(pair_dir / f"transform__{kind_t}.yaml", extra={**meta, "ncc": fr.ncc})
        fits[selected].transform.save_yaml(pair_dir / "transform.yaml", extra={**meta, "ncc": fits[selected].ncc})
        rows += _rows(f"{s}->{target}", "to_target", fits, img[target], img[s], mask)
        print(f"{s} -> {target}: " + "  ".join(f"{k} {fr.ncc:.3f}" for k, fr in fits.items()))

    # self: second blank trial onto the first (same session)
    for s, trials in blanks.items():
        if len(trials) < 2:
            continue
        a, b = (flatten_vessels(t.image, **prep) for t in trials[:2])
        fits = register(a, b, mask, **fit_kw)
        rows += _rows(f"{s}#{trials[1].trial_id}->{s}#{trials[0].trial_id}", "self", fits, a, b, mask)

    # held-out trials: each further trial fitted onto the target on its own, against the session's transform
    if fit_on == "first":
        for s, trials in blanks.items():
            ref = to_target[s][selected].transform if s != target else MatrixTransform.identity(img[target].shape)
            for t in trials[1:]:
                h = flatten_vessels(t.image, **prep)
                fh = register(img[target], h, mask, **fit_kw)[selected]
                rows.append({"pair": f"{s}#{t.trial_id}->{target}#{fit_trials[target][0].trial_id}",
                             "kind": "heldout_trial", "type": selected, "ncc": round(fh.ncc, 4),
                             "ncc_with_fit_transform": round(score(img[target], h, mask, ref)[0], 4),
                             "mean_diff_px": round(_mean_diff(fh.transform, ref, mask), 3),
                             **{k: round(v, 4) for k, v in fh.transform.summary().items()}})
                print(f"held-out {s}#{t.trial_id}: {rows[-1]['mean_diff_px']:.3f} px from the fit-trial transform")

    # same day: direct fit, and the same pair through the target
    by_day: dict[str, list[str]] = {}
    for s in blanks:
        by_day.setdefault(s[:6], []).append(s)
    for day, sessions in by_day.items():
        for a, b in itertools.combinations(sorted(sessions), 2):
            fits = register(img[b], img[a], mask, **fit_kw)
            rows += _rows(f"{a}->{b}", "same_day", fits, img[b], img[a], mask)
            if target in (a, b):
                continue
            for kind_t in fits:
                via = to_target[b][kind_t].transform.invert().compose(to_target[a][kind_t].transform)
                rows.append({"pair": f"{a}->{b}", "kind": "via_target", "type": kind_t,
                             "mean_diff_px": round(_mean_diff(via, fits[kind_t].transform, mask), 3),
                             **{k: round(v, 4) for k, v in via.summary().items()}})

    # the current transforms (processed-H5 landmarks), where they share the target
    h5_root = _path(cfg["h5_register_root"], repo, target)
    for s, fits in to_target.items():
        p = h5_root / f"{monkey}__{target}__{s}" / "transform.yaml"
        if not p.is_file():
            continue
        h5, raw = SessionTransform.load_yaml(p)
        ref = "rigid" if "rigid" in fits else selected
        rows.append({"pair": f"{s}->{target}", "kind": "vs_h5", "type": ref,
                     "mean_diff_px": round(_mean_diff(h5, fits[ref].transform, mask), 3),
                     "rotation_deg": round(float(h5.rotation_deg), 4), "shift_row": round(float(h5.dy_row), 4),
                     "shift_col": round(float(h5.dx_col), 4), "ncc": round(score(
                         img[target], img[s], mask, MatrixTransform.from_params(
                             "rigid", [h5.rotation_deg, h5.dy_row, h5.dx_col]))[0], 4)})

    # sessions with no raw blank file: keep their script-14 transform (copied, marked) so the pipeline finds all here
    sources = [{"session": target, "source": "target (identity)"}]
    sources += [{"session": s, "source": f"raw blank, {selected}"} for s in to_target]
    # ... or, when script 14 never used this target: script 14 onto ``fallback_via.session``, then the raw-blank fit
    # of that session onto the target (T = R(via -> target) ∘ S14(s -> via))
    via_cfg = cfg.get("fallback_via") or {}
    if via_cfg and str(via_cfg["session"]) in to_target:
        via = str(via_cfg["session"])
        via_root = _path(via_cfg["h5_root"], repo, via)
        r_via = to_target[via][selected].transform
        for p in sorted(via_root.glob(f"{monkey}__{via}__*/transform.yaml")):
            s = p.parent.name.split("__")[-1]
            chain = r_via.compose(as_matrix(SessionTransform.load_yaml(p)[0]))
            if s in to_target:                       # a direct fit exists: score the chain against it
                rows.append({"pair": f"{s}->{via}->{target}", "kind": "via_chain", "type": selected,
                             "mean_diff_px": round(_mean_diff(chain, to_target[s][selected].transform, mask), 3),
                             "ncc": round(score(img[target], img[s], mask, chain)[0], 4)})
                continue
            if s in blanks or s == target:
                continue
            chain.save_yaml(out_dir / f"{monkey}__{target}__{s}" / "transform.yaml", extra={
                "fixed_session": target, "moving_session": s, "monkey": monkey,
                "source": f"no raw blank file: script 14 ({s} -> {via}, {via_root.name}), "
                          f"then raw blank {selected} ({via} -> {target})"})
            sources.append({"session": s, "source": f"script 14 to {via}, then raw blank {via} -> {target}"})
            print(f"{s}: no raw blank file, chained through {via}")
        chk = [r["mean_diff_px"] for r in rows if r.get("kind") == "via_chain"]
        if chk:
            print(f"chain check on sessions with a direct fit: median {np.median(chk):.2f} px, max {max(chk):.2f} px")
    if cfg.get("fallback_to_h5"):
        for p in sorted(h5_root.glob(f"{monkey}__{target}__*/transform.yaml")):
            s = p.parent.name.split("__")[-1]
            if s in blanks:
                continue
            raw = yaml.safe_load(p.read_text()) or {}
            raw["source"] = "script 14 (vessel landmarks on processed H5 frames): no raw blank file for this session"
            dst = out_dir / p.parent.name / "transform.yaml"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(yaml.safe_dump(raw, sort_keys=False))
            sources.append({"session": s, "source": "script 14 (no raw blank file)"})
            print(f"{s}: no raw blank file, keeps the script-14 transform")
    pd.DataFrame(sources).to_csv(out_dir / "registration_sources.csv", index=False)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    print(f"Wrote {out_dir / 'summary.csv'} ({len(table)} rows)")

    if not args.no_eval:
        _evaluate(cfg, repo, out_dir, target, monkey, img, mask, types, fit_kw, to_target, by_day, h5_root,
                  figures=not args.no_figures, blanks=blanks)

    if not args.no_figures and to_target:
        sessions = list(to_target)
        fig, axes = plt.subplots(len(sessions), 4, figsize=(10.5, 2.7 * len(sessions)), squeeze=False)
        for i, s in enumerate(sessions):
            fr = to_target[s][selected]
            warped = fr.transform.apply_to_map(img[s], cval=np.nan)
            ident, _ = score(img[target], img[s], mask, MatrixTransform.identity())
            cb = (np.add.outer(np.arange(100) // 12, np.arange(100) // 12) % 2).astype(bool)
            check = np.where(cb, img[target], warped)
            panels = [(img[s], f"{s} (moving)"), (_overlay(img[target], img[s], mask), f"before · NCC {ident:.3f}"),
                      (_overlay(img[target], np.nan_to_num(warped, nan=0.0), mask), f"after {selected} · NCC {fr.ncc:.3f}"),
                      (check, "checkerboard after")]
            for j, (im, title) in enumerate(panels):
                ax = axes[i, j]
                ax.imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest")
                ax.set_title(title, fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Raw-blank registration onto {target} (green = {target}, magenta = moving; grey = agreement)",
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
        fig.savefig(out_dir / "qc_to_target.png", dpi=110)
        plt.close(fig)
        print(f"Wrote {out_dir / 'qc_to_target.png'}")


if __name__ == "__main__":
    main()
