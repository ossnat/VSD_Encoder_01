"""Shared loading for the final runs: predictions on the V1 evaluation area, one condition per shape / letter @ session."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from src.paths import project_root

REPO = project_root()
RUNS = REPO / "experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a"
MODELS = {"average map": "mean_map", "full linear map": "flattened", "pixel-wise": "local", "C+1": "global",
          "C+1 + learned Schira": "global_schirafit", "combined": "schira_residual", "all-in": "schirafit_residual", "gain": "gain"}
FLAT_PART = ("flattened", "schira_residual", "schirafit_residual")   # final6: one shared penalty for the full linear part
SETS = {"new shape": ["new-shape"], "new location": [f"new-location-{s}" for s in ("201118a", "201118c", "201118d")],
        "new shape and location": ["shapes-to-letters"]}
SHAPES = {"bar_vertical_1": "vertical bar", "bar_horizontal_1": "horizontal bar", "triangle_contour_0.8": "triangle",
          "circle_contour_0.6": "circle 0.6", "filled_circle_0.3": "disc 0.3", "filled_circle_0.6": "disc 0.6",
          "filled_circle_0.8": "disc 0.8", "point_0.05": "point 0.05", "point_0.1": "point 0.1"}


def group(cond: str) -> str:
    """Balanced scores: five shape groups (both bars, triangle, circles, points) or six letters."""
    c = cond.split("@")[0]
    return "points" if c.startswith("point") else "circles" if "circle" in c else c


def folder(key: str, tag: str, prefix: str):
    if prefix == "final6" and key not in FLAT_PART:     # models without a full linear part did not change: same runs as final5
        prefix = "final5"
    return RUNS / f"{key}__{prefix}-{tag}"


@lru_cache(None)
def v1_area(prefix: str) -> np.ndarray:
    return np.load(folder("global", "new-shape", prefix) / "fit_pixels.npy")


def load(key: str, tag: str, prefix: str, area: np.ndarray | None = None) -> list[dict]:
    """One dict per fold: y, add (what the model adds for the image), avg (training mean map), cond; on ``area`` (default V1)."""
    d = folder(key, tag, prefix); px = np.load(d / "fit_pixels.npy"); area = v1_area(prefix) if area is None else area
    idx = -np.ones(px.shape, int); idx[px] = np.arange(px.sum()); at = idx[area]; out = []
    for f in sorted((d / "predictions").glob("*.npz")):
        z = np.load(f); pick = lambda a: np.where(at >= 0, np.asarray(a, float)[..., np.maximum(at, 0)], np.nan)
        cond = np.array([f"{s}@{t}" if s.startswith("letter") else s for s, t in zip(z["stimulus_id"].astype(str), z["date"].astype(str))])
        out.append(dict(fold=f.stem, y=pick(z["y"]), add=pick(z["yhat"].astype(float) - z["yhat_train_mean"]), avg=pick(z["y_train_mean"]),
                        cond=cond, trial=z["trial_global_id"]))
    return out
