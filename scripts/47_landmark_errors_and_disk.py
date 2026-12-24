#!/usr/bin/env python3
"""Hand-marked vessel junctions (script 14c) as an independent check of the raw-blank registration (script 14b).

Uses the 14b config (target, frames, fit trials, vessel filter) and ``landmarks_file``. Sessions without marks are
skipped. All errors are in target camera pixels: the session's marked junction, moved by a transform, against the same
junction marked in the target.

1. Per junction (``junction_errors.csv``, ``junction_errors.png``):
   * ``err_registration``: after the image-based rigid fit on the ``mask_radius_px`` disk (the pipeline transform).
   * ``err_landmark_rigid``: after the rigid transform fitted to the marks themselves (least squares). This is the
     floor for any rigid registration of this session: what is left is marking noise plus tissue deformation.
   * ``uncertain``: the junction ids given in ``--uncertain`` (shown hollow in the figure; medians also without them).
2. Disk radius (``disk_radius.csv``, ``disk_radius.png``): the rigid fit repeated with ``--radii`` and scored by the
   median junction error per session. The landmark error does not depend on the disk, so radii compare fairly.

Medians, not means: one badly placed mark should not drive the result.

Example::

    scripts/py scripts/47_landmark_errors_and_disk.py --uncertain 3 9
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

from src.paths import project_root, resolve_data_path
from src.session_register.matrix_transform import MatrixTransform
from src.session_register.raw_blank import disk_mask, flatten_vessels, index_raw_blanks, session_image
from src.session_register.raw_fit import register


def rigid_from_points(src: np.ndarray, dst: np.ndarray) -> MatrixTransform:
    """Least-squares rigid (rotation + shift, no scale) taking ``src`` (n, 2 row/col) onto ``dst``."""
    sc, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc).T @ (dst - dc))
    d = np.sign(np.linalg.det(u @ vt))
    r = (u @ np.diag([1.0, d]) @ vt).T
    m = np.eye(3)
    m[:2, :2], m[:2, 2] = r, dc - r @ sc
    return MatrixTransform(m, "rigid")


def errors(t: MatrixTransform, mov: np.ndarray, fix: np.ndarray) -> np.ndarray:
    r, c = t.apply_to_points(mov[:, 0], mov[:, 1])
    return np.hypot(r - fix[:, 0], c - fix[:, 1])


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    ap.add_argument("--uncertain", nargs="*", default=[], help="junction ids marked with less confidence")
    ap.add_argument("--radii", nargs="+", type=float, default=[25, 30, 35, 40, 45])
    ap.add_argument("--out", type=Path, default=None, help="default: <14b output dir>/landmarks")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    target, sel = str(cfg["target_session"]), str(cfg["selected_type"])
    out = args.out or resolve_data_path(str(cfg["output_dir"]).replace("{target}", target), repo) / "landmarks"
    out.mkdir(parents=True, exist_ok=True)
    unc = {str(u) for u in args.uncertain}

    lm = yaml.safe_load(resolve_data_path(cfg["landmarks_file"], repo).read_text())["sessions"]
    if target not in lm:
        raise SystemExit(f"the target {target} has no marks")
    blanks = index_raw_blanks(resolve_data_path(cfg["raw_dir"], repo), frames=tuple(cfg["frames"]), year=str(cfg["year"]))
    first = str(cfg.get("fit_trials", "all")) == "first"
    prep = dict(flat_sigma_px=float(cfg["flat_sigma_px"]), smooth_sigma_px=float(cfg["smooth_sigma_px"]))
    img = {s: flatten_vessels(session_image(v[:1] if first else v), **prep) for s, v in blanks.items()}
    fit_kw = dict(types=[t for t in ("translation", "rigid") if t in cfg["transform_types"]],
                  max_rotation_deg=float(cfg["max_rotation_deg"]), step_deg=float(cfg["rotation_step_deg"]))
    sessions = [s for s in lm if s != target and s in img]
    print(f"target {target}; marked sessions: {', '.join(sessions)}; uncertain junctions: {sorted(unc) or 'none'}")

    def pts(s, ids):
        return np.array([lm[s][i] for i in ids], float)

    # ------------------------------------------------------------------ 1. per junction
    rows = []
    reg_dir = resolve_data_path(str(cfg["output_dir"]).replace("{target}", target), repo)
    for s in sessions:
        ids = sorted(set(lm[s]) & set(lm[target]), key=int)
        mov, fix = pts(s, ids), pts(target, ids)
        t_reg, _ = MatrixTransform.load_yaml(reg_dir / f"{cfg['monkey']}__{target}__{s}" / f"transform__{sel}.yaml")
        t_lm = rigid_from_points(mov, fix)
        e_reg, e_lm = errors(t_reg, mov, fix), errors(t_lm, mov, fix)
        for i, a, b, (r, c) in zip(ids, e_reg, e_lm, fix):
            rows.append(dict(session=s, junction=i, uncertain=i in unc, row=r, col=c,
                             err_registration=round(float(a), 3), err_landmark_rigid=round(float(b), 3)))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "junction_errors.csv", index=False)

    def med(g, col, sure_only=False):
        g = g[~g.uncertain] if sure_only else g
        return round(float(g[col].median()), 2) if len(g) else np.nan

    summ = pd.DataFrame([dict(session=s, n=len(g), n_uncertain=int(g.uncertain.sum()),
                              registration_median=med(g, "err_registration"),
                              registration_median_sure=med(g, "err_registration", True),
                              registration_max=round(float(g.err_registration.max()), 2),
                              landmark_rigid_median=med(g, "err_landmark_rigid"),
                              landmark_rigid_median_sure=med(g, "err_landmark_rigid", True))
                         for s, g in tab.groupby("session", sort=False)])
    summ.to_csv(out / "junction_summary.csv", index=False)
    print("\nper session (px): registration = pipeline rigid fit; landmark_rigid = rigid fitted to the marks (floor)")
    print(summ.to_string(index=False))
    by_j = tab.groupby("junction").err_registration.median().sort_values(ascending=False).round(2)
    print("\nmedian registration error per junction over sessions (px), largest first:\n" + by_j.to_string())

    # figure: target vessel image, each junction coloured by its median error over sessions
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    t_img = img[target]
    vmax = max(3.0, float(tab.groupby("junction")[["err_registration", "err_landmark_rigid"]].median().max().max()))
    lo, hi = np.percentile(t_img, [2, 98])
    for ax, col, title in [(axes[0], "err_registration", "after the pipeline registration (rigid, image-based)"),
                           (axes[1], "err_landmark_rigid", "after a rigid fit to the marks (floor for rigid)")]:
        ax.imshow(t_img, cmap="gray", vmin=lo, vmax=hi)
        ax.add_patch(plt.Circle((49.5, 49.5), float(cfg["mask_radius_px"]), fill=False, color="#5ac8fa", lw=0.8))
        g = tab.groupby("junction").agg(row=("row", "first"), col=("col", "first"), err=(col, "median"),
                                        unc=("uncertain", "first"))
        sc = ax.scatter(g.col, g.row, c=g.err, cmap="viridis", vmin=0, vmax=vmax, s=110,
                        edgecolors=np.where(g.unc, "#ff3b30", "white"), linewidths=1.2)
        for j, r in g.iterrows():
            ax.text(r.col + 2.2, r.row - 1.5, f"{j}: {r.err:.1f}", color="#ffd60a", fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, label="median error over sessions (px)")
    fig.suptitle(f"Hand-marked junctions on {target} (labels: id: median error px; red ring = marked as uncertain; "
                 f"blue circle = {cfg['mask_radius_px']:.0f} px fit disk)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "junction_errors.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ 2. disk radius
    drows = []
    for rad in args.radii:
        mask = disk_mask(img[target].shape, radius_px=rad)
        for s in sessions:
            ids = sorted(set(lm[s]) & set(lm[target]), key=int)
            t = register(img[target], img[s], mask, **fit_kw)["rigid"].transform
            e = errors(t, pts(s, ids), pts(target, ids))
            sure = np.array([i not in unc for i in ids])
            drows.append(dict(radius_px=rad, session=s, median_err=round(float(np.median(e)), 3),
                              median_err_sure=round(float(np.median(e[sure])), 3) if sure.any() else np.nan))
        print(f"radius {rad:.0f} px done")
    dt = pd.DataFrame(drows)
    dt.to_csv(out / "disk_radius.csv", index=False)
    piv = dt.pivot(index="session", columns="radius_px", values="median_err")
    print("\nmedian junction error (px) per session and disk radius:\n" + piv.round(2).to_string())
    print("median over sessions:\n" + dt.groupby("radius_px")[["median_err", "median_err_sure"]].median().round(2).to_string())

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for s, g in dt.groupby("session"):
        ax.plot(g.radius_px, g.median_err, marker="o", ms=3, lw=1, alpha=0.6, label=s)
    m = dt.groupby("radius_px").median_err.median()
    ax.plot(m.index, m.values, marker="D", color="k", lw=2, label="median over sessions")
    floor = float(summ.landmark_rigid_median.median())
    ax.axhline(floor, color="#8c8c8c", ls="--", lw=1, label=f"rigid fit to the marks ({floor:.2f} px)")
    ax.set_xlabel("fit disk radius (px)")
    ax.set_ylabel("median junction error (px)")
    ax.set_title("Which disk radius registers best? (lower = better)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "disk_radius.png", dpi=130)
    plt.close(fig)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
