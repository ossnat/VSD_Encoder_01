"""The learned-Schira step recovers a known camera shift, and leaves a correct map (nearly) alone."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from src.paths import project_root
from src.retinotopy.revised import load_revised_geometry
from src.schira_encoding.geometry_learn import learn_geometry
from src.schira_encoding.lut import build_schira_lut
from src.stimuli.render import RenderConfig


def _outline(shape: str) -> np.ndarray:
    m = np.zeros((210, 210)); r, c = 26, 21                    # centre of the shapes: 0.6, -0.75 deg at 35 px/deg
    if shape == "v": m[r - 17:r + 18, c] = 1
    if shape == "h": m[r, c - 17:c + 18] = 1
    if shape == "ring":
        t = np.linspace(0, 2 * np.pi, 200); m[np.round(r + 10 * np.sin(t)).astype(int), np.round(c + 10 * np.cos(t)).astype(int)] = 1
    if shape == "far": m[r + 10:r + 25, c + 25] = 1
    return m


@pytest.mark.parametrize("shift", [(0.0, 0.0), (4.0, -3.0)])
def test_recovers_shift(shift):
    geom = load_revised_geometry(project_root() / "configs/schira/revised.yaml", "revised_201118")
    lut = build_schira_lut(geometry=geom, anchor_session="201118a")
    px = np.zeros((100, 100), bool); px[25:70, 20:85] = True; px &= lut.valid
    true = replace(geom, anchor_cam=tuple(a + complex(shift[1], shift[0]) for a in geom.anchor_cam))
    tl = build_schira_lut(geometry=true, anchor_session="201118a")
    at = [np.nan_to_num(tl.stim_row, nan=-99), np.nan_to_num(tl.stim_col, nan=-99)]
    ex = [(o, gaussian_filter(map_coordinates(gaussian_filter(o, 1.0), at, order=1), 2.0)[px], False) for o in map(_outline, ("v", "h", "ring", "far"))]
    g = learn_geometry(geom, lut, px, ex, RenderConfig())
    ok = px & g.lut.valid & tl.valid
    err = np.hypot(g.lut.stim_row - tl.stim_row, g.lut.stim_col - tl.stim_col)[ok]
    base = np.hypot(lut.stim_row - tl.stim_row, lut.stim_col - tl.stim_col)[ok & lut.valid]
    assert g.r_after >= g.r_before
    assert np.median(err) < max(0.35 * np.median(base), 0.6), (g.values, np.median(err), np.median(base))
