"""Script 14's vessel tracing (two vessels, six labelled stations, rigid fit), run on the raw blank images.

Used only to compare methods: the same tracing as script 14 (``vessels.stability_ridge_landmarks`` with the script-14
config), but its input is the raw blank vessel image instead of the processed H5 frames.

Input: each raw blank trial is cut into ``n_chunks`` blocks of frames; the mean of each block, flattened
(``flatten_vessels``), is one entry of the stack the tracing expects (it needs ≥ 2 images; it traces the dark troughs
of the stack mean). ``flat_sigma_px = 4``: with the 8 px used for the disk fit, the tracing found the vessels in only 2
of 10 sessions, and in none on the raw counts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.session_register.config import load_config
from src.session_register.fit import match_landmarks_by_id, rigid_from_point_pairs
from src.session_register.raw_blank import RawBlank, flatten_vessels, load_raw_blank
from src.session_register.raw_eval import as_matrix
from src.session_register.transform import default_center_xy
from src.session_register.vessels import stability_ridge_landmarks


@dataclass(frozen=True)
class Traced:
    session: str
    image: np.ndarray            # the stack mean the tracing ran on
    landmarks: np.ndarray        # (n, 2) row, col
    ids: np.ndarray              # (n, 2) (curve, station)
    ridge_mask: np.ndarray
    roi: np.ndarray


def trace_session(session: str, trials: list[RawBlank], trace_config: str | Path, *, flat_sigma_px: float = 4.0,
                  smooth_sigma_px: float = 0.7, n_chunks: int = 10, frames=(1, 256), repo=None) -> Traced:
    cfg = load_config(trace_config, moving_session=session, repo=repo)
    edges = np.linspace(frames[0], frames[1], n_chunks + 1).astype(int)
    stack = np.stack([flatten_vessels(load_raw_blank(t.path, frames=(int(a), int(b))).image,
                                      flat_sigma_px=flat_sigma_px, smooth_sigma_px=smooth_sigma_px)
                      for t in trials for a, b in zip(edges[:-1], edges[1:])])
    res = stability_ridge_landmarks(stack, cfg=cfg)
    return Traced(session, res.mean_map, np.asarray(res.landmarks, float).reshape(-1, 2),
                  np.asarray(res.landmark_ids).reshape(-1, 2), res.ridge_mask, res.roi)


def traced_transform(moving: Traced, fixed: Traced):
    """Rigid moving → fixed from the stations both share (Kabsch, as script 14); None if fewer than 2 match."""
    mf, mm, _ = match_landmarks_by_id(fixed.landmarks, fixed.ids, moving.landmarks, moving.ids)
    if len(mf) < 2:
        return None
    shape = fixed.image.shape
    st = rigid_from_point_pairs(mm, mf, center_xy=default_center_xy(shape), spatial_size=tuple(shape))
    return as_matrix(st, shape)
