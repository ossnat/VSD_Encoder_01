#!/usr/bin/env python3
"""Remove the movement (blood-vessel) pattern from every trial's window-mean map; writes a new window folder.

A shift of the brain by (dr, dc) px between baseline and response changes the normalised map by
-(dr, dc) . grad(log vessel image). Per trial, the map's fine detail (3 px high-pass, 44 px disk, own camera) is
regressed on that gradient of the session's own raw blank image (two numbers per trial) and the fitted pattern is
subtracted. No stimulus information is used. A session without a raw blank borrows another session's image through
the blood-vessel alignment (``--borrow``; 270618b <- 100718b, the best of 13 candidates by explained variance).

The input folder is not changed. Output: averaged/<monkey>/<window>_movefix/trials/*.nc, its manifests, and
encoding_pairs/<monkey>/<window>_movefix/manifest.parquet.

    scripts/py scripts/01e_movement_correction.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, yaml
from scipy.ndimage import gaussian_filter as gf, map_coordinates
from src.paths import project_root, resolve_data_path
from src.schira_encoding.io import load_session_transform
from src.session_register.matrix_transform import MatrixTransform
from src.session_register.raw_blank import index_raw_blanks, session_image

YY, XX = np.mgrid[:100, :100].astype(float)
DISK = (YY - 49.5) ** 2 + (XX - 49.5) ** 2 < 44 ** 2
W = np.maximum(gf(DISK.astype(float), 3), 1e-3)


def highpass(a: np.ndarray) -> np.ndarray:
    return np.where(DISK, a - gf(np.where(DISK, a, 0), 3) / W, 0)[DISK]


def main() -> None:
    repo = project_root(); ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-id", default="win_0035_0046"); ap.add_argument("--monkey", default="gandalf")
    ap.add_argument("--borrow", nargs="*", default=["270618b=100718b"])
    ap.add_argument("--raw-config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    a = ap.parse_args(); cfg = yaml.safe_load(a.raw_config.read_text()); anchor = str(cfg["target_session"]); new = a.window_id + "_movefix"
    rp = lambda p: resolve_data_path(p, repo); base = "Data/VSD_Encoder_01"
    reg = rp(cfg["output_dir"].replace("{target}", anchor))
    T = lambda s: load_session_transform(session=s, anchor_session=anchor, monkey=a.monkey, register_root=reg) or MatrixTransform.identity()
    raw = index_raw_blanks(rp(cfg["raw_dir"]), frames=tuple(cfg["frames"]), year=str(cfg["year"]))
    log = {s: gf(np.log(np.asarray(session_image(t), float).reshape(100, 100)), .7) for s, t in raw.items()}
    for b in a.borrow:
        dst, src = b.split("=")
        r, c = T(dst).apply_to_points(YY.ravel(), XX.ravel()); r, c = T(src).invert().apply_to_points(r, c)
        log[dst] = map_coordinates(log[src], [r, c], order=1, mode="nearest").reshape(100, 100)
    pairs = pd.read_parquet(rp(f"{base}/encoding_pairs/{a.monkey}/{a.window_id}/manifest.parquet"))
    out = rp(f"{base}/averaged/{a.monkey}/{new}/trials"); out.mkdir(parents=True, exist_ok=True); rows = []
    for s, g in pairs.groupby(pairs.date.astype(str)):
        G = np.array(np.gradient(log[s])); H = np.stack([highpass(v) for v in G], 1)
        for t in g.itertuples():
            with xr.open_dataarray(rp(t.nc_path)) as da: da = da.load()
            y = da.values.astype(float); b = np.linalg.lstsq(H, highpass(np.nan_to_num(y, nan=np.nanmean(y))), rcond=None)[0]
            fixed = da.copy(data=(y - np.tensordot(b, G, 1)).astype(np.float32))
            fixed.attrs.update(window_id=new, movement_correction="script 01e", movement_row=float(-b[0]), movement_col=float(-b[1]))
            fixed.to_netcdf(out / Path(t.nc_path).name)
            rows.append((t.trial_global_id, s, -b[0], -b[1]))
    p = pairs.copy(); p["window_id"] = new; p["nc_path"] = [f"{base}/averaged/{a.monkey}/{new}/trials/{Path(x).name}" for x in p.nc_path]
    dst = rp(f"{base}/encoding_pairs/{a.monkey}/{new}"); dst.mkdir(parents=True, exist_ok=True); p.to_parquet(dst / "manifest.parquet", index=False)
    m = pd.DataFrame(rows, columns=["trial_global_id", "session", "movement_row_px", "movement_col_px"]); m.to_csv(out.parent / "movement.csv", index=False)
    print(len(m), "trials written to", out); print(m.assign(px=np.hypot(m.movement_row_px, m.movement_col_px)).groupby("session").px.median().round(4).to_string())


if __name__ == "__main__":
    main()
