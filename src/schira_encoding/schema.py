"""Path helpers for Schira-based encoding artifacts.

Layout under the root (``paths.schira_encoding_root``, default ``experiments/schira_and_reg_revised``)::

    lut/lut__set-<set>__anchor-<session>__vsd-HxW__canvas-C__input-I.npz
    features_warped/<model>_<layer>__anchor-<session>/maps/<h5_session>__<condition>.npy
    <model>_<layer>__anchor-<session>/                 one folder per CNN layer and anchor camera
        leave_stimulus_out/                            global-channel ridge, leave-stimulus-out
        leave_location_out/                            global-channel ridge, leave-location-out (letters)
        leave_all_letters_out_201118d/                 global-channel ridge, no letter in training, letters test
        local_ridge/, local_ridge_leave_…_out/         per-pixel ridge (same leaves, ``local_ridge_`` prefix)
    compare/                                           script 29: all runs side by side

Each global-channel test folder holds ``params.yaml``, the model(s) (``folds/<fold_id>.joblib`` or
``global_channel_ridge.joblib``) and the report of ``src/schira_encoding/report.py``: ``orig_vs_pred.png``,
``metrics.png``, ``summary.json``, ``per_stimulus.csv``, ``maps.npz``.

Non-default Schira values add ``__schira-<model>`` to the folder names. The monkey, the set and the window are recorded in each run's ``params.yaml``, not in the path. Only a
window other than ``DEFAULT_WINDOW`` and a loss ROI other than ``DEFAULT_LOSS_ROI`` are added to the names.
The LUT keeps the set name, because one anchor camera can have several geometries.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_WINDOW = "win_0035_0046"
DEFAULT_LOSS_ROI = "noise_ceiling_hull"


def schira_encoding_root(root: Path, monkey: str) -> Path:  # noqa: ARG001 (one monkey; kept for callers)
    return Path(root)


def lut_path(
    root: Path,
    monkey: str,
    *,
    schira_set: str,
    anchor_session: str,
    spatial_h: int,
    spatial_w: int,
    canvas_size: int,
    input_size: int,
) -> Path:
    """Static geometry LUT on the anchor camera grid."""
    name = (
        f"lut__set-{schira_set}__anchor-{anchor_session}"
        f"__vsd-{spatial_h}x{spatial_w}"
        f"__canvas-{canvas_size}__input-{input_size}.npz"
    )
    return schira_encoding_root(root, monkey) / "lut" / name


def _run_name(model_slug: str, feature_layer: str, anchor_session: str, window_id: str | None = None,
              schira_set: str | None = None) -> str:
    name = f"{model_slug}_{feature_layer}__anchor-{anchor_session}"
    if schira_set and "__" in schira_set:                  # non-default Schira values: revised_100718__joint_100718_201118
        name = f"{name}__schira-{schira_set.split('__', 1)[1]}"
    if window_id and window_id != DEFAULT_WINDOW:
        name = f"{name}__{window_id}"
    return name


def warped_feature_dir(
    root: Path,
    monkey: str,
    *,
    model_slug: str,
    feature_layer: str,
    schira_set: str,
    anchor_session: str,
) -> Path:
    return schira_encoding_root(root, monkey) / "features_warped" / _run_name(
        model_slug, feature_layer, anchor_session, schira_set=schira_set)


def warped_feature_map_path(
    root: Path,
    monkey: str,
    *,
    model_slug: str,
    feature_layer: str,
    schira_set: str,
    anchor_session: str,
    h5_session: str,
    condition: str,
) -> Path:
    return (
        warped_feature_dir(
            root,
            monkey,
            model_slug=model_slug,
            feature_layer=feature_layer,
            schira_set=schira_set,
            anchor_session=anchor_session,
        )
        / "maps"
        / f"{h5_session}__{condition}.npy"
    )


def loo_protocol_leaf(
    protocol: str,
    loss_roi: str,
    date_prefix: str | None = None,
    run_tag: str | None = None,
) -> str:
    """LOO leaf: ``leave_stimulus_out`` / ``leave_location_out`` (old protocols: ``loo_<A|B|C>``), plus ``_<roi>`` if
    not the noise-ceiling hull, ``__dates-…``, ``__<tag>``."""
    leaf = f"leave_{protocol}_out" if protocol in {"stimulus", "location"} else f"loo_{protocol}"
    if loss_roi and loss_roi not in {"none", "full", DEFAULT_LOSS_ROI}:
        leaf = f"{leaf}_{loss_roi}"
    if date_prefix:
        leaf = f"{leaf}__dates-{date_prefix}"
    if run_tag:
        leaf = f"{leaf}__{run_tag}"
    return leaf


def run_dir(
    root: Path,
    monkey: str,
    window_id: str,
    model_slug: str,
    feature_layer: str,
    *,
    anchor_session: str,
    schira_set: str | None = None,
) -> Path:
    """One folder per CNN layer and anchor camera (and non-default Schira values); its results live under it."""
    return schira_encoding_root(root, monkey) / _run_name(model_slug, feature_layer, anchor_session, window_id,
                                                          schira_set)


def local_ridge_output_dir(
    root: Path,
    monkey: str,
    window_id: str,
    model_slug: str,
    feature_layer: str,
    *,
    schira_set: str,
    anchor_session: str,
    run_tag: str | None = None,
) -> Path:
    leaf = "local_ridge" + (f"__{run_tag}" if run_tag else "")
    return run_dir(root, monkey, window_id, model_slug, feature_layer, anchor_session=anchor_session,
                   schira_set=schira_set) / leaf


def local_ridge_loo_dir(
    root: Path,
    monkey: str,
    window_id: str,
    model_slug: str,
    feature_layer: str,
    *,
    schira_set: str,
    anchor_session: str,
    protocol: str,
    loss_roi: str,
    date_prefix: str | None = None,
    run_tag: str | None = None,
) -> Path:
    """LOO leaf for per-pixel local ridge."""
    return run_dir(root, monkey, window_id, model_slug, feature_layer, anchor_session=anchor_session,
                   schira_set=schira_set) / (
        "local_ridge_" + loo_protocol_leaf(protocol, loss_roi, date_prefix, run_tag)
    )


def global_channel_ridge_loo_dir(
    root: Path,
    monkey: str,
    window_id: str,
    model_slug: str,
    feature_layer: str,
    *,
    schira_set: str,
    anchor_session: str,
    protocol: str,
    loss_roi: str,
    date_prefix: str | None = None,
    run_tag: str | None = None,
) -> Path:
    """LOO leaf for global channel ridge."""
    return run_dir(root, monkey, window_id, model_slug, feature_layer, anchor_session=anchor_session,
                   schira_set=schira_set) / (
        loo_protocol_leaf(protocol, loss_roi, date_prefix, run_tag)
    )


def global_channel_letters_dir(
    root: Path,
    monkey: str,
    window_id: str,
    model_slug: str,
    feature_layer: str,
    *,
    anchor_session: str,
    test_session: str,
    schira_set: str | None = None,
    loss_roi: str = DEFAULT_LOSS_ROI,
) -> Path:
    """Leave-all-letters-out: global channel ridge trained without any letter, tested on one letter session."""
    leaf = f"leave_all_letters_out_{test_session}"
    if loss_roi and loss_roi not in {"none", "full", DEFAULT_LOSS_ROI}:
        leaf = f"{leaf}_{loss_roi}"
    return run_dir(root, monkey, window_id, model_slug, feature_layer, anchor_session=anchor_session,
                   schira_set=schira_set) / leaf
