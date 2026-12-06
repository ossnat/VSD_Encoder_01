"""Shared path / batch helpers for Schira encoding scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.paths import project_root, resolve_data_path
from src.schira_encoding.lut import SchiraLUT
from src.schira_encoding.schema import warped_feature_map_path
from src.schira_encoding.targets import is_anchor_session, warp_target_to_anchor
from src.schira_encoding.warp_features import warp_feature_map
import yaml

from src.session_register.matrix_transform import MatrixTransform
from src.session_register.transform import SessionTransform


def resolve_output_root(path_str: str, repo: Path | None = None) -> Path:
    """Resolve ``Data/...`` via workspace; otherwise relative to the repo."""
    repo = repo or project_root()
    s = str(path_str)
    if s.startswith("Data/"):
        return resolve_data_path(s, repo)
    p = Path(s)
    if p.is_absolute():
        return p
    return (repo / p).resolve()


def load_target_map(nc_path: Path, spatial_size: tuple[int, int]) -> np.ndarray:
    da = xr.open_dataarray(nc_path)
    image = da.values.astype(np.float32)
    da.close()
    height, width = spatial_size
    if image.shape != (height, width):
        raise ValueError(f"Expected target shape {(height, width)}, got {image.shape}")
    return image


def load_session_transform(
    *,
    session: str,
    anchor_session: str,
    monkey: str,
    register_root: Path | None,
) -> SessionTransform | MatrixTransform | None:
    """Moving → anchor transform from ``register_root``: a script-14 rigid (``SessionTransform``) or a script-14b
    matrix transform (``transform_class: matrix``); both warp maps with the same ``apply_to_map``."""
    if is_anchor_session(session, anchor_session):
        return None
    if register_root is None:
        raise FileNotFoundError(
            f"Session {session} is not the anchor {anchor_session}; "
            "set paths.session_register_root and ensure transform.yaml exists."
        )
    yaml_path = (
        register_root / f"{monkey}__{anchor_session}__{session}" / "transform.yaml"
    )
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Missing session registration for {session}: {yaml_path}"
        )
    raw = yaml.safe_load(yaml_path.read_text()) or {}
    if raw.get("transform_class") == "matrix":
        return MatrixTransform.from_mapping(raw)
    transform, _ = SessionTransform.load_yaml(yaml_path)
    return transform


def stimulus_label(row) -> str:
    """Human-readable stimulus name for plot titles."""
    text = str(getattr(row, "stimulus_text", "") or "").strip()
    if text and text.lower() not in {"nan", "none"}:
        return text
    shape = str(getattr(row, "shape_type", "") or "").strip()
    color = str(getattr(row, "color", "") or "").strip()
    parts = [p for p in (shape, color) if p and p.lower() not in {"nan", "none"}]
    return " ".join(parts) if parts else str(getattr(row, "condition", ""))


def build_schira_xy(
    pairs: pd.DataFrame,
    *,
    repo: Path,
    out_root: Path,
    monkey: str,
    model_slug: str,
    feature_layer: str,
    schira_set: str,
    anchor_session: str,
    spatial_size: tuple[int, int],
    register_root: Path | None,
    lut: SchiraLUT | None = None,
    features_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack warped features ``(n,C,H,W)`` and anchor-aligned targets ``(n,H,W)``.

    ``lut=None`` reads the shared ``features_warped`` cache (one geometry).
    A fold-specific :class:`~src.schira_encoding.lut.SchiraLUT` warps the raw
    CNN maps in memory instead, so each leave-one-out fold can use its own fit.
    """
    if lut is not None and features_root is None:
        raise ValueError("features_root is required when lut is set")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    cache: dict[str, SessionTransform | None] = {}
    warped_cache: dict[tuple[str, str], np.ndarray] = {}
    for row in pairs.itertuples(index=False):
        session = str(row.date)
        condition = str(row.condition)
        if session not in cache:
            cache[session] = load_session_transform(
                session=session,
                anchor_session=anchor_session,
                monkey=monkey,
                register_root=register_root,
            )
        if lut is None:
            feat_path = warped_feature_map_path(
                out_root,
                monkey,
                model_slug=model_slug,
                feature_layer=feature_layer,
                schira_set=schira_set,
                anchor_session=anchor_session,
                h5_session=session,
                condition=condition,
            )
            if not feat_path.exists():
                raise FileNotFoundError(
                    f"Missing warped features {feat_path}. "
                    "Run scripts/11_warp_features_to_vsd.py first."
                )
            x = np.load(feat_path)
        else:
            key = (session, condition)
            x = warped_cache.get(key)
            if x is None:
                from src.DL_features.schema import stimulus_map_path

                src = stimulus_map_path(
                    features_root,
                    monkey,
                    model_slug,
                    feature_layer,
                    session,
                    condition,
                )
                if not src.exists():
                    raise FileNotFoundError(f"Missing feature map: {src}")
                x = warp_feature_map(np.load(src), lut)
                warped_cache[key] = x
        y = load_target_map(resolve_data_path(row.nc_path, repo), spatial_size)
        y = warp_target_to_anchor(y, cache[session])
        xs.append(x)
        ys.append(y)
    return np.stack(xs, axis=0), np.stack(ys, axis=0)
