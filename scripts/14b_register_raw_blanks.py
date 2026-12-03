#!/usr/bin/env python3
"""Register every session onto a target session using raw blank trials (un-normalized vessel images).

For each session with a raw blank file (``raw_dir``), fit the transform ladder (translation → rigid → similarity →
affine → projective) from that session's vessel image onto the target's, and write:

    {output_dir}/{monkey}__{target}__{session}/transform__{type}.yaml   one per fitted type
    {output_dir}/{monkey}__{target}__{session}/transform.yaml           = ``selected_type``
    {output_dir}/summary.csv                                            all checks below, one row per pair × type
    {output_dir}/qc_to_target.png                                       before / after overlays per session

Checks in ``summary.csv`` (column ``kind``):

* ``to_target``  session → target.
* ``self``       second blank trial → first blank trial of the same session (should be the identity).
* ``same_day``   session → another session of the same day, fitted directly (Joanna's assumption: the camera did
                 not move within a day, so this should be close to the identity).
* ``via_target`` same-day pair through the target: ``T(b→target)⁻¹ ∘ T(a→target)``, compared with the direct fit
                 (column ``mean_diff_px``: how far the two disagree; a consistency check of the registration).
* ``vs_h5``      the current transform (vessel landmarks on the processed H5 frames, script 14) compared with the
                 raw-blank fit of the same type family (``mean_diff_px``), when both share the target.

``mean_disp_px`` / ``max_disp_px``: how far the transform moves the pixels of the fit mask.
``extra_vs_lower_px``: mean distance between this type's and the next-lower type's mapping over the mask, i.e. what
the extra parameters change.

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
from src.session_register.raw_fit import register, score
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


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    ap.add_argument("--target", default=None, help="override target_session")
    ap.add_argument("--types", nargs="+", default=None, choices=TRANSFORM_TYPES, help="override transform_types")
    ap.add_argument("--no-figures", action="store_true")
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
    img = {s: flatten_vessels(session_image(v), **prep) for s, v in blanks.items()}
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
                "trials_fixed": [t.trial_id for t in blanks[target]], "trials_moving": [t.trial_id for t in blanks[s]],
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

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    print(f"Wrote {out_dir / 'summary.csv'} ({len(table)} rows)")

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
