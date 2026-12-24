"""Raw (un-normalized) blank trials as vessel images for session registration.

Source: ``Data/VSD_Encoder_01/MP_based_blank_per_session/*.mat``, one blank trial per file (MATLAB v5 struct fields at
top level). ``frame_original`` holds raw camera counts as ``(10000, 256)`` = pixels × frames (10 ms frames); pixels are
stored row by row (C order), which lines up with the H5 maps. Frame 0 is empty (zeros). ``frame_zero_norm`` is
``frame_original`` divided by the per-pixel mean of frames 24–26 (Joanna's DC), so it is not used here: dividing by
the DC removes most of the vessel contrast.

The session name comes from the struct (``date`` = DDMM, ``session`` = letter), never from the file name.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

SPATIAL_SIZE = (100, 100)


@dataclass(frozen=True)
class RawBlank:
    session: str            # e.g. "100718a"
    trial_id: int
    path: Path
    image: np.ndarray       # (100, 100) mean raw counts over the chosen frames


def session_name(date_ddmm: str, letter: str, year: str = "18") -> str:
    """``("1007", "a") -> "100718a"``."""
    d = str(date_ddmm).strip()
    if len(d) != 4 or not d.isdigit():
        raise ValueError(f"date must be DDMM, got {date_ddmm!r}")
    return f"{d}{year}{str(letter).strip()}"


def load_raw_blank(path: str | Path, *, frames: tuple[int, int] = (1, 256), year: str = "18") -> RawBlank:
    """Mean raw image over ``frames`` (half-open) of one blank-trial file."""
    path = Path(path)
    m = loadmat(path, squeeze_me=True)
    raw = np.asarray(m["frame_original"], dtype=np.float64)
    n_px = SPATIAL_SIZE[0] * SPATIAL_SIZE[1]
    if raw.ndim != 2 or raw.shape[0] != n_px:
        raise ValueError(f"{path.name}: expected ({n_px}, n_frames) frame_original, got {raw.shape}")
    a, b = int(frames[0]), int(frames[1])
    image = raw[:, a:b].mean(axis=1).reshape(SPATIAL_SIZE)          # C order: matches the H5 maps
    return RawBlank(session_name(m["date"], m["session"], year), int(m["ctx_trial_id"]), path, image)


def index_raw_blanks(raw_dir: str | Path, *, frames: tuple[int, int] = (1, 256),
                     year: str = "18") -> dict[str, list[RawBlank]]:
    """All blank trials in ``raw_dir`` grouped by session (trials sorted by trial id)."""
    out: dict[str, list[RawBlank]] = {}
    for p in sorted(Path(raw_dir).glob("*.mat")):
        rb = load_raw_blank(p, frames=frames, year=year)
        dup = [t for t in out.get(rb.session, []) if t.trial_id == rb.trial_id]
        if dup:
            raise ValueError(f"{rb.session} trial {rb.trial_id} appears twice: {dup[0].path.name} and {p.name}")
        out.setdefault(rb.session, []).append(rb)
    return {s: sorted(v, key=lambda r: r.trial_id) for s, v in sorted(out.items())}


def session_image(trials: list[RawBlank]) -> np.ndarray:
    """Mean raw image over a session's blank trials."""
    if not trials:
        raise ValueError("no trials")
    return np.mean([t.image for t in trials], axis=0)


def flatten_vessels(image: np.ndarray, *, flat_sigma_px: float = 8.0, smooth_sigma_px: float = 0.7,
                    clip_percentiles: tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    """Remove the illumination fall-off and keep the vessel pattern.

    ``image / blur(image, flat_sigma) - 1`` (a ratio high-pass: dark vessels become negative, independent of how bright
    the surrounding cortex is lit), then a light blur against pixel noise and a percentile clip against bright specks.
    """
    x = np.asarray(image, dtype=np.float64)
    background = gaussian_filter(x, float(flat_sigma_px))
    flat = x / np.maximum(background, 1e-9) - 1.0
    if smooth_sigma_px and smooth_sigma_px > 0:
        flat = gaussian_filter(flat, float(smooth_sigma_px))
    lo, hi = np.percentile(flat, clip_percentiles)
    return np.clip(flat, lo, hi)


def disk_mask(shape: tuple[int, int] = SPATIAL_SIZE, *, radius_px: float = 35.0,
              center_rc: tuple[float, float] | None = None) -> np.ndarray:
    """Disk inside the chamber (the chamber ring is left out: it belongs to the chamber, not to the cortex)."""
    h, w = shape
    cy, cx = center_rc if center_rc is not None else ((h - 1) / 2.0, (w - 1) / 2.0)
    rr, cc = np.mgrid[:h, :w]
    return np.hypot(rr - cy, cc - cx) <= float(radius_px)
