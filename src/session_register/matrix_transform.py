"""General 2D camera transform as a 3×3 homogeneous matrix: moving camera pixels → fixed (target) pixels.

Covers the whole ladder used by the raw-blank registration: translation, rigid, similarity, affine and projective.
Same conventions as :class:`~src.session_register.transform.SessionTransform`: points are ``(row, col)``, row down,
col right; ``apply_to_map(image)`` resamples a *moving* image onto the *fixed* grid; positive rotation is
counter-clockwise on the displayed image.

Parameter vectors (all about the image centre ``c``, local coordinates ``q = p - c``):

=============  ==============================================================================
translation    ``[ty, tx]``
rigid          ``[theta_deg, ty, tx]``
similarity     ``[theta_deg, log_scale, ty, tx]``
affine         ``[d00, d01, d10, d11, ty, tx]``  with ``A = I + [[d00, d01], [d10, d11]]``
projective     affine + ``[h0, h1]``  (perspective row ``[h0, h1] / PROJ_SCALE``)
=============  ==============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import map_coordinates

TRANSFORM_TYPES = ("translation", "rigid", "similarity", "affine", "projective")
N_PARAMS = {"translation": 2, "rigid": 3, "similarity": 4, "affine": 6, "projective": 8}
PROJ_SCALE = 1000.0     # perspective terms are tiny in pixel units; scale them so the optimiser sees O(1) numbers


def _rot(theta_deg: float) -> np.ndarray:
    t = np.deg2rad(float(theta_deg))
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def local_matrix(transform_type: str, params) -> np.ndarray:
    """3×3 matrix in centred coordinates for a parameter vector of ``transform_type``."""
    p = np.asarray(params, dtype=np.float64)
    if transform_type not in N_PARAMS or p.size != N_PARAMS[transform_type]:
        raise ValueError(f"{transform_type!r} needs {N_PARAMS.get(transform_type)} parameters, got {p.size}")
    k = np.eye(3)
    if transform_type == "translation":
        k[:2, 2] = p
    elif transform_type == "rigid":
        k[:2, :2] = _rot(p[0])
        k[:2, 2] = p[1:3]
    elif transform_type == "similarity":
        k[:2, :2] = np.exp(p[1]) * _rot(p[0])
        k[:2, 2] = p[2:4]
    else:
        k[:2, :2] = np.eye(2) + p[:4].reshape(2, 2)
        k[:2, 2] = p[4:6]
        if transform_type == "projective":
            k[2, :2] = p[6:8] / PROJ_SCALE
    return k


def params_from_local(transform_type: str, k: np.ndarray) -> np.ndarray:
    """Parameter vector of ``transform_type`` for a local matrix of a *lower or equal* type (used to warm-start)."""
    k = np.asarray(k, dtype=np.float64)
    k = k / k[2, 2]
    a, t = k[:2, :2], k[:2, 2]
    if transform_type == "translation":
        return t.copy()
    if transform_type in ("rigid", "similarity"):
        theta = float(np.rad2deg(np.arctan2(a[1, 0], a[0, 0])))
        if transform_type == "rigid":
            return np.array([theta, *t])
        scale = float(np.sqrt(abs(np.linalg.det(a))))
        return np.array([theta, np.log(scale), *t])
    d = (a - np.eye(2)).ravel()
    if transform_type == "affine":
        return np.array([*d, *t])
    return np.array([*d, *t, *(k[2, :2] * PROJ_SCALE)])


@dataclass(frozen=True)
class MatrixTransform:
    """``p_fixed ~ M @ [row, col, 1]`` (projective division for the projective type)."""

    matrix: np.ndarray
    transform_type: str = "affine"
    spatial_size: tuple[int, int] = (100, 100)
    params: tuple[float, ...] = field(default=())
    center_rc: tuple[float, float] = (49.5, 49.5)

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=np.float64)
        if m.shape != (3, 3):
            raise ValueError(f"matrix must be 3×3, got {m.shape}")
        if self.transform_type not in TRANSFORM_TYPES:
            raise ValueError(f"Unknown transform_type {self.transform_type!r}")
        object.__setattr__(self, "matrix", m / m[2, 2])

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_params(cls, transform_type: str, params, *, center_rc=(49.5, 49.5),
                    spatial_size=(100, 100)) -> MatrixTransform:
        c = np.eye(3)
        c[:2, 2] = center_rc
        c_inv = np.eye(3)
        c_inv[:2, 2] = -np.asarray(center_rc, dtype=np.float64)
        m = c @ local_matrix(transform_type, params) @ c_inv
        return cls(m, transform_type, tuple(int(s) for s in spatial_size),
                   tuple(float(x) for x in np.asarray(params, float)), tuple(float(x) for x in center_rc))

    @classmethod
    def identity(cls, spatial_size=(100, 100)) -> MatrixTransform:
        return cls(np.eye(3), "translation", tuple(spatial_size), (0.0, 0.0))

    def local(self) -> np.ndarray:
        """This transform in centred coordinates (for warm-starting a higher type)."""
        c = np.eye(3)
        c[:2, 2] = self.center_rc
        c_inv = np.eye(3)
        c_inv[:2, 2] = -np.asarray(self.center_rc, dtype=np.float64)
        return c_inv @ self.matrix @ c

    # ---------------------------------------------------------------- use
    def invert(self) -> MatrixTransform:
        return MatrixTransform(np.linalg.inv(self.matrix), self.transform_type, self.spatial_size, (),
                               self.center_rc)

    def compose(self, other: MatrixTransform) -> MatrixTransform:
        """``self ∘ other``: apply ``other`` first, then ``self``."""
        kinds = TRANSFORM_TYPES.index
        kind = max(self.transform_type, other.transform_type, key=kinds)
        return MatrixTransform(self.matrix @ other.matrix, kind, self.spatial_size, (), self.center_rc)

    def apply_to_points(self, rows, cols, *, inverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
        m = np.linalg.inv(self.matrix) if inverse else self.matrix
        r = np.asarray(rows, dtype=np.float64)
        c = np.asarray(cols, dtype=np.float64)
        w = m[2, 0] * r + m[2, 1] * c + m[2, 2]
        return (m[0, 0] * r + m[0, 1] * c + m[0, 2]) / w, (m[1, 0] * r + m[1, 1] * c + m[1, 2]) / w

    def apply_to_map(self, image: np.ndarray, *, inverse: bool = False, cval: float = 0.0,
                     order: int = 1) -> np.ndarray:
        """``inverse=False``: moving image → fixed grid. ``inverse=True``: fixed image → moving grid."""
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError(f"Expected a 2D image, got shape {image.shape}")
        rr, cc = np.mgrid[: image.shape[0], : image.shape[1]].astype(np.float64)
        # each output pixel samples the input at the inverse-mapped position
        src_r, src_c = self.apply_to_points(rr, cc, inverse=not inverse)
        out = map_coordinates(image, [src_r, src_c], order=int(order), mode="constant", cval=float(cval),
                              prefilter=order > 1)
        return out.astype(np.float32)

    def displacement_px(self, mask: np.ndarray | None = None) -> np.ndarray:
        """``|T(p) - p|`` at every pixel (or the pixels of ``mask``), in pixels."""
        h, w = self.spatial_size
        rr, cc = np.mgrid[:h, :w].astype(np.float64)
        r2, c2 = self.apply_to_points(rr, cc)
        d = np.hypot(r2 - rr, c2 - cc)
        return d[mask] if mask is not None else d

    def summary(self) -> dict[str, float]:
        """Rotation, scale along the two principal axes, shear-free stretch ratio and centre shift (readable numbers)."""
        k = self.local()
        a = k[:2, :2]
        u, s, vt = np.linalg.svd(a)
        rot = u @ vt
        return {
            "rotation_deg": float(np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0]))),
            "scale_major": float(s[0]),
            "scale_minor": float(s[1]),
            "shift_row": float(k[0, 2]),
            "shift_col": float(k[1, 2]),
            "perspective": float(np.hypot(k[2, 0], k[2, 1])),
        }

    # ---------------------------------------------------------------- io
    def to_mapping(self) -> dict[str, Any]:
        return {
            "transform_class": "matrix",
            "transform_type": self.transform_type,
            "matrix_rc": [[float(x) for x in row] for row in self.matrix],
            "params": [float(x) for x in self.params],
            "center_rc": [float(x) for x in self.center_rc],
            "spatial_size": [int(s) for s in self.spatial_size],
            "convention": "p_fixed ~ matrix_rc @ [row, col, 1]; moving camera -> fixed (target) camera",
            **{k: round(v, 6) for k, v in self.summary().items()},
        }

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> MatrixTransform:
        return cls(np.asarray(data["matrix_rc"], dtype=np.float64), str(data["transform_type"]),
                   tuple(int(s) for s in data.get("spatial_size", (100, 100))),
                   tuple(float(x) for x in data.get("params", ())),
                   tuple(float(x) for x in data.get("center_rc", (49.5, 49.5))))

    def save_yaml(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        payload = dict(extra or {})
        payload.update(self.to_mapping())
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False))

    @classmethod
    def load_yaml(cls, path: str | Path) -> tuple[MatrixTransform, dict[str, Any]]:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_mapping(raw), raw
