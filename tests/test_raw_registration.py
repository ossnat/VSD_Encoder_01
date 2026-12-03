"""Raw-blank session registration: matrix transform, session naming, recovery of known warps."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.session_register.matrix_transform import N_PARAMS, MatrixTransform, local_matrix, params_from_local
from src.session_register.raw_blank import disk_mask, session_name
from src.session_register.raw_fit import register
from src.session_register.transform import SessionTransform


def _vessel_like(seed: int = 3) -> np.ndarray:
    """Branching dark lines on a smooth background (enough structure to pin rotation, scale and shear)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((100, 100))
    for _ in range(14):
        r, c = rng.uniform(15, 85, 2)
        ang = rng.uniform(0, np.pi)
        for t in np.linspace(-25, 25, 300):
            rr, cc = int(round(r + t * np.sin(ang))), int(round(c + t * np.cos(ang)))
            if 0 <= rr < 100 and 0 <= cc < 100:
                img[rr, cc] -= 1.0
    return gaussian_filter(img, 1.2) + 0.05 * gaussian_filter(rng.normal(size=(100, 100)), 1.0)


def test_session_name():
    assert session_name("1007", "a") == "100718a"
    assert session_name("2905", "a") == "290518a"
    with pytest.raises(ValueError):
        session_name("107", "a")


@pytest.mark.parametrize("kind,params", [
    ("translation", [2.0, -3.0]),
    ("rigid", [7.0, 2.0, -3.0]),
    ("similarity", [-5.0, np.log(1.04), 1.0, 2.0]),
    ("affine", [0.03, -0.02, 0.01, 0.05, 1.5, -2.0]),
    ("projective", [0.03, -0.02, 0.01, 0.05, 1.5, -2.0, 0.3, -0.2]),
])
def test_params_roundtrip_and_inverse(kind, params):
    t = MatrixTransform.from_params(kind, params)
    assert np.allclose(params_from_local(kind, t.local()), params, atol=1e-9)
    r, c = np.array([10.0, 50.0, 80.0]), np.array([20.0, 40.0, 70.0])
    r2, c2 = t.apply_to_points(r, c)
    r3, c3 = t.invert().apply_to_points(r2, c2)
    assert np.allclose(r3, r) and np.allclose(c3, c)
    assert local_matrix(kind, params).shape == (3, 3) and len(t.params) == N_PARAMS[kind]


def test_matches_session_transform_convention():
    """Same rotation / shift numbers give the same mapping as the existing rigid SessionTransform."""
    st = SessionTransform(rotation_deg=12.0, translation_xy=(3.0, -2.0), transform_type="rigid")
    mt = MatrixTransform.from_params("rigid", [12.0, -2.0, 3.0])      # [theta, dy_row, dx_col]
    r, c = np.array([5.0, 60.0, 90.0]), np.array([30.0, 10.0, 75.0])
    assert np.allclose(st.apply_to_points(r, c), mt.apply_to_points(r, c))
    img = _vessel_like()
    assert np.allclose(st.apply_to_map(img), mt.apply_to_map(img), atol=1e-4)


def test_yaml_roundtrip(tmp_path):
    t = MatrixTransform.from_params("affine", [0.03, -0.02, 0.01, 0.05, 1.5, -2.0])
    t.save_yaml(tmp_path / "t.yaml", extra={"moving_session": "x"})
    t2, raw = MatrixTransform.load_yaml(tmp_path / "t.yaml")
    assert raw["moving_session"] == "x" and np.allclose(t2.matrix, t.matrix)


@pytest.mark.parametrize("kind,params", [
    ("rigid", [9.0, 2.5, -3.5]),
    ("similarity", [-6.0, np.log(1.05), -2.0, 1.5]),
    ("affine", [0.04, -0.03, 0.02, -0.02, 1.0, 2.0]),
])
def test_register_recovers_known_warp(kind, params):
    fixed = _vessel_like()
    truth = MatrixTransform.from_params(kind, params)
    moving = truth.apply_to_map(fixed, inverse=True, order=3)        # moving = fixed seen through T⁻¹
    mask = disk_mask(radius_px=33.0)
    fit = register(fixed, moving, mask, types=("rigid", "similarity", "affine"))[kind]
    err = np.hypot(*(np.subtract(fit.transform.apply_to_points(*np.nonzero(mask)),
                                 truth.apply_to_points(*np.nonzero(mask)))))
    assert err.mean() < 0.3, f"{kind}: mean error {err.mean():.3f} px"


def test_identity_for_identical_images():
    img = _vessel_like()
    fit = register(img, img, disk_mask(radius_px=33.0), types=("rigid", "similarity"))["similarity"]
    assert fit.transform.displacement_px(disk_mask(radius_px=33.0)).max() < 0.1
