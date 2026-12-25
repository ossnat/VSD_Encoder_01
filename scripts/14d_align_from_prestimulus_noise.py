#!/usr/bin/env python3
"""Blood-vessel alignment of a session that has no raw blank file, from the noise of its own recordings.

The processed H5 trials are divided by each pixel's own baseline, which removes the static vessel image. The noise stays:
relative noise is higher where the camera gets less light, i.e. on the dark vessels. So the s.d. over the pre-stimulus
frames (3-21), averaged over trials and inverted, is a vessel image. It correlates with the raw blank image of the
same session in all 12 sessions that have one (r = 0.48 to 0.64, inside the 35 px disk).

The session's noise image is aligned rigidly (script 14b's fit and settings) onto the target's noise image, and onto
the raw blank image of every other session, whose trusted raw-blank transform then leads to the target. The result is
the median rotation and shift over these routes. ``--check`` sessions go through the same steps without using their own
raw blank and are compared with their raw-blank transform: the expected error.

    scripts/py scripts/14d_align_from_prestimulus_noise.py --session 270618b --check 100718b 230518b 130618c 240718b

Writes ``transform.yaml`` for ``--session`` into the RAW_{target} folder (the previous file is kept as
``transform__previous.yaml``) and ``prestimulus_noise_check.csv``. ``--dry-run`` writes nothing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from src.paths import project_root, resolve_data_path
from src.schira_encoding.io import load_session_transform
from src.session_register.matrix_transform import MatrixTransform
from src.session_register.raw_blank import disk_mask, flatten_vessels, index_raw_blanks
from src.session_register.raw_fit import register

CENTRE = np.array([49.5, 49.5])


def noise_image(session: str, pairs: pd.DataFrame, repo: Path, flat_kw: dict) -> np.ndarray:
    g = pairs[pairs.date.astype(str) == session]
    total = 0.0
    with h5py.File(resolve_data_path(g.target_file.iloc[0], repo)) as f:
        for name in g.trial_dataset:
            total = total + f[name][:, 3:22].astype(np.float32).std(1)
    v = np.asarray(total, float).reshape(100, 100) / len(g)
    v[~np.isfinite(v)] = np.nanmedian(v[np.isfinite(v)])
    return -flatten_vessels(v, **flat_kw)


def rigid_params(t) -> np.ndarray:
    r, c = t.apply_to_points(np.array([CENTRE[0], CENTRE[0] + 1]), np.array([CENTRE[1], CENTRE[1]]))
    return np.array([np.degrees(np.arctan2(c[1] - c[0], r[1] - r[0])), r[0] - CENTRE[0], c[0] - CENTRE[1]])


def mean_diff(a, b, mask) -> float:
    rr, cc = (v.astype(float) for v in np.nonzero(mask))
    (r1, c1), (r2, c2) = a.apply_to_points(rr, cc), b.apply_to_points(rr, cc)
    return float(np.hypot(r1 - r2, c1 - c2).mean())


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--check", nargs="*", default=[])
    ap.add_argument("--config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    ap.add_argument("--window-id", default="win_0035_0046")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    target, monkey = str(cfg["target_session"]), str(cfg["monkey"])
    out = resolve_data_path(cfg["output_dir"].replace("{target}", target), repo)
    flat_kw = dict(flat_sigma_px=float(cfg["flat_sigma_px"]), smooth_sigma_px=float(cfg["smooth_sigma_px"]))
    mask = disk_mask(radius_px=float(cfg["mask_radius_px"]))
    fit_kw = dict(types=("rigid",), max_rotation_deg=float(cfg["max_rotation_deg"]), step_deg=float(cfg["rotation_step_deg"]))
    pairs = pd.read_parquet(resolve_data_path(
        f"Data/VSD_Encoder_01/encoding_pairs/{monkey}/{a.window_id}/manifest.parquet", repo))
    raw = {s: flatten_vessels(t[0].image, **flat_kw) for s, t in index_raw_blanks(
        resolve_data_path(cfg["raw_dir"], repo), frames=tuple(cfg["frames"]), year=str(cfg["year"])).items()}
    if a.session in raw:
        raise SystemExit(f"{a.session} has a raw blank file: use script 14b")
    trusted = {s: load_session_transform(session=s, anchor_session=target, monkey=monkey, register_root=out)
               or MatrixTransform.identity() for s in raw}
    target_noise = noise_image(target, pairs, repo, flat_kw)

    rows, result = [], None
    for s in [a.session, *a.check]:
        img = noise_image(s, pairs, repo, flat_kw)
        routes = [register(target_noise, img, mask, **fit_kw)["rigid"].transform]
        for via in raw:
            if via[:6] == s[:6]:                       # same day: too easy for the check sessions, none for --session
                continue
            routes.append(trusted[via].compose(register(raw[via], img, mask, **fit_kw)["rigid"].transform))
        p = np.median([rigid_params(t) for t in routes], axis=0)
        t = MatrixTransform.from_params("rigid", p, center_rc=tuple(CENTRE), spatial_size=(100, 100))
        spread = np.array([mean_diff(t, r, mask) for r in routes])
        rows.append(dict(session=s, n_routes=len(routes), rotation_deg=p[0], shift_row=p[1], shift_col=p[2],
                         route_diff_median_px=np.median(spread), route_diff_max_px=spread.max(),
                         error_vs_raw_blank_px=mean_diff(t, trusted[s], mask) if s in trusted else np.nan))
        if s == a.session:
            result = t
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    if a.dry_run:
        return
    table.to_csv(out / "prestimulus_noise_check.csv", index=False)
    d = out / f"{monkey}__{target}__{a.session}"
    d.mkdir(exist_ok=True)
    f = d / "transform.yaml"
    if f.is_file() and not (d / "transform__previous.yaml").exists():
        (d / "transform__previous.yaml").write_text(f.read_text())
    src = "no raw blank file: pre-stimulus noise of the H5 trials, rigid, median over routes (script 14d)"
    head = dict(fixed_session=target, moving_session=a.session, monkey=monkey, source=src)
    f.write_text(yaml.safe_dump({**head, **result.to_mapping()}, sort_keys=False))
    src_csv = pd.read_csv(out / "registration_sources.csv")
    src_csv.loc[src_csv.session == a.session, "source"] = "pre-stimulus noise (script 14d), rigid"
    src_csv.to_csv(out / "registration_sources.csv", index=False)
    print("wrote", f)


if __name__ == "__main__":
    main()
