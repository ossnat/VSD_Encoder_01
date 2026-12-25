"""Outline ("ink") of a rendered stimulus: |gray level - background|, scaled to 0-1."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def stimulus_outline(path: Path | str) -> np.ndarray:
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    d = np.abs(g - np.median(g))
    return d / max(d.max(), 1e-9)
