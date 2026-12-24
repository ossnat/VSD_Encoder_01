#!/usr/bin/env python3
"""Across-condition split-half reliability → global convex-hull ROI.

Unlike per-stimulus hulls (union) or pooled-trial concat:

  1. Per stimulus: odd/even split (same convention as noise-ceiling helpers),
     average within each half → one odd mean map + one even mean map.
  2. Stack mean maps across stimuli → ``(n_stim, H, W)`` odd and even stacks.
  3. Per pixel: Pearson r of the length-``n_stim`` odd vs even vectors.
  4. Spearman-Brown: ``r_sb = 2r / (1 + r)``.
  5. Threshold high-r pixels → convex hull → filled mask.

ROI window default: ``configs/windows/evoked_35_46.yaml`` (raw
``win_0035_0046``, frames ``[35, 46)`` / 35–45 inclusive). This window is
for **ROI creation only** and need not match the LOO / ridge analysis
window — pass any window YAML via ``--window``. Use a ``*_zscore.yaml``
window for baseline-zscored maps (pairs under that ``window_id`` must
exist). LOO loads the installed mask file regardless of its own
``--window``. Official install defaults to the naive hull at thr=0.90.

Usage:
  scripts/py experiments/noise_ceiling_roi/across_condition/\\
    compute_across_condition_reliability.py
  scripts/py experiments/noise_ceiling_roi/across_condition/\\
    compute_across_condition_reliability.py --default-threshold 0.85
  scripts/py experiments/noise_ceiling_roi/across_condition/\\
    compute_across_condition_reliability.py \\
    --window configs/windows/evoked_35_46.yaml
  scripts/py experiments/noise_ceiling_roi/across_condition/\\
    compute_across_condition_reliability.py \\
    --window configs/windows/evoked_35_42_zscore.yaml

Registered (opt-in): warp every trial map onto the Schira anchor camera with
the encoding pipeline's ``warp_target_to_anchor`` / ``load_session_transform``
before the reliability computation. Outputs get an ``__<tag>`` suffix,
figures go to ``figures/registered/``, and the official mask is never
installed (``--skip-placeholder`` is required):
  scripts/py experiments/noise_ceiling_roi/across_condition/\\
    compute_across_condition_reliability.py --skip-placeholder \\
    --session-register-root Data/VSD_Encoder_01/session_register/RAW_100718a \\
    --output-tag reg-raw-rigid
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from experiments.noise_ceiling_roi.nc_roi_utils import (
    DEFAULT_CONFIG,
    DEFAULT_INVENTORY,
    DEFAULT_KEEP_TOP_N,
    DEFAULT_MIN_COMPONENT_PIXELS,
    DEFAULT_WINDOW,
    blank_pairs_from_encoding,
    build_across_condition_half_stacks,
    cleaned_hull_from_r_map,
    global_pattern_r,
    load_pairs,
    mask_to_bbox,
    overlay_hull,
    overlay_seed_mask,
    overlay_seed_pixels,
    pixel_correlate_stacks,
    spearman_brown_map,
)
from src.evaluation.plotting import _shared_limits
from src.paths import project_root
from src.schira_encoding.io import load_session_transform, resolve_output_root
from src.plotting_colormaps import VSD_CMAP

HERE = Path(__file__).resolve().parent
SCHIRA_CONFIG = project_root() / "configs/schira_encoding/default.yaml"
PARENT_EXPERIMENT = HERE.parent
PLACEHOLDER_MASK = (
    PARENT_EXPERIMENT / "rois" / "global_noise_ceiling_hull__mask.npy"
)
# Across-condition per-pixel r is high (mean ~0.62); include cutoffs above 0.8
# so naive hulls are not all near-full FOV.
DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
# Install naive (magenta) hull by default for --loss-roi noise_ceiling_hull.
DEFAULT_INSTALL_THRESHOLD = 0.90
DEFAULT_INSTALL_VARIANT = "naive"  # naive | cleaned


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def plot_overview(
    *,
    r_map: np.ndarray,
    grand_mean: np.ndarray,
    r_half_pattern: float,
    r_sb_pattern: float,
    n_stimuli: int,
    peak_r: float,
    mean_r: float,
    output_path: Path,
    use_sb_map: bool = False,
) -> None:
    """Grand mean of half-means + across-condition reliability map."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display_map = spearman_brown_map(r_map) if use_sb_map else r_map
    map_label = "r_sb" if use_sb_map else "r"
    h, w = display_map.shape
    extent = (-0.5, w - 0.5, h - 0.5, -0.5)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    lo, hi = _shared_limits([grand_mean])
    im0 = axes[0].imshow(
        grand_mean, cmap=VSD_CMAP, vmin=lo, vmax=hi, origin="upper", extent=extent
    )
    axes[0].set_title("Grand mean (across-condition half-means)", fontsize=10)
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        display_map,
        cmap=VSD_CMAP,
        vmin=-1.0,
        vmax=1.0,
        origin="upper",
        extent=extent,
    )
    axes[1].set_title(
        f"Across-condition split-half ({map_label})\n"
        f"peak={peak_r:.3f}  mean={mean_r:.3f}",
        fontsize=10,
    )
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle(
        f"Across-condition reliability  |  n_stimuli={n_stimuli}  |  "
        f"pattern r_half={r_half_pattern:.3f}  r_sb={r_sb_pattern:.3f}",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hull_figure(
    *,
    r_map: np.ndarray,
    cleaned_seeds: np.ndarray,
    cleaned_hull_vertices: np.ndarray,
    naive_hull_vertices: np.ndarray,
    threshold: float,
    min_component_pixels: int,
    n_above: int,
    n_after_cc: int,
    n_hull_cleaned: int,
    n_hull_naive: int,
    r_half_pattern: float,
    r_sb_pattern: float,
    n_stimuli: int,
    peak_r: float,
    mean_r: float,
    output_path: Path,
    use_sb_map: bool = False,
    threshold_on: str = "r",
) -> None:
    """Reliability map with cleaned seeds + cleaned/naive hull overlays."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display_map = spearman_brown_map(r_map) if use_sb_map else r_map
    map_label = "r_sb" if use_sb_map else "r"
    h, w = display_map.shape
    extent = (-0.5, w - 0.5, h - 0.5, -0.5)
    fov = float(h * w) if h * w else float("nan")
    fov_cleaned = n_hull_cleaned / fov if fov else float("nan")
    fov_naive = n_hull_naive / fov if fov else float("nan")

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 5.8), layout="constrained")
    im = ax.imshow(
        display_map,
        cmap=VSD_CMAP,
        vmin=-1.0,
        vmax=1.0,
        origin="upper",
        extent=extent,
    )
    if n_after_cc > 0:
        overlay_seed_mask(ax, cleaned_seeds, color="cyan", alpha=0.55, s=12.0)
    elif n_above > 0:
        thr_map = spearman_brown_map(r_map) if threshold_on == "r_sb" else r_map
        overlay_seed_pixels(ax, thr_map, threshold=threshold)
    if naive_hull_vertices.shape[0] >= 3:
        overlay_hull(
            ax,
            naive_hull_vertices.astype(np.float64),
            color="magenta",
            linewidth=1.6,
            fill=False,
            underlay=True,
        )
    if cleaned_hull_vertices.shape[0] > 0:
        overlay_hull(
            ax,
            cleaned_hull_vertices.astype(np.float64),
            color="lime",
            linewidth=2.8,
            fill=True,
            fill_alpha=0.12,
        )
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    empty_note = "  (no cleaned seeds)" if n_after_cc == 0 else ""
    ax.set_title(
        f"Across-condition ({map_label})  thr={threshold:.2f} on {threshold_on}  "
        f"min_cc={min_component_pixels}{empty_note}\n"
        f"cyan=cleaned seeds  lime=cleaned hull  magenta=naive hull\n"
        f"n_above={n_above}  n_after_cc={n_after_cc}  "
        f"n_hull_clean={n_hull_cleaned} ({100.0 * fov_cleaned:.1f}% FOV)  "
        f"naive={n_hull_naive} ({100.0 * fov_naive:.1f}%)\n"
        f"peak={peak_r:.3f}  mean={mean_r:.3f}",
        fontsize=9,
    )
    fig.suptitle(
        f"Across-condition global  |  n_stimuli={n_stimuli}  |  "
        f"pattern r_half={r_half_pattern:.3f}  r_sb={r_sb_pattern:.3f}",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_roi_yaml(
    *,
    output_path: Path,
    mask_path: Path,
    map_shape: tuple[int, int],
    window_id: str,
    threshold: float,
    threshold_on: str,
    hull_variant: str,
    hull_vertices: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    n_above: int,
    n_after_cc: int | None,
    n_hull: int,
    n_stimuli: int,
    stimulus_ids: list[str],
    r_half_pattern: float,
    r_sb_pattern: float,
    peak_r: float,
    mean_r: float,
    normalization: str,
    min_component_pixels: int | None,
    keep_top_n: int | None,
    is_default: bool,
    roi_tag: str = "",
    extra: dict | None = None,
) -> None:
    """Write across-condition convex-hull ROI metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = map_shape
    fov = h * w
    thr_tag = f"{threshold:.2f}"
    if hull_variant == "cleaned":
        method = "noise_ceiling_across_condition_split_half_cleaned_convex_hull"
        mask_def = (
            "Cleaned convex hull: threshold across-condition split-half "
            f"{threshold_on} map → 8-connected components "
            f"(area >= min_component_pixels"
            + (
                f", keep_top_n={keep_top_n}"
                if keep_top_n is not None
                else ""
            )
            + ") → convex hull of surviving seeds. "
            "Per stimulus: odd/even trial split → half-mean maps; stack across "
            "stimuli (N=n_stimuli); per-pixel Pearson of length-N odd vs even."
        )
    else:
        method = "noise_ceiling_across_condition_split_half_convex_hull"
        mask_def = (
            "Naive convex hull of all pixels with "
            f"{threshold_on} >= reliability_threshold on the across-condition "
            "split-half r_map (does not exclude scatter). Per stimulus: "
            "odd/even trial split → half-mean maps; stack across stimuli "
            "(N=n_stimuli); per-pixel Pearson of length-N odd vs even."
        )
    payload: dict = {
        "roi_id": f"global_across_condition_{hull_variant}_hull_thr{thr_tag}{roi_tag}",
        "window_id": window_id,
        "method": method,
        "hull_variant": hull_variant,
        "status": "default" if is_default else "proposed",
        "map_shape": list(map_shape),
        "mask_npy": mask_path.name,
        "mask_definition": mask_def,
        "reliability_threshold": float(threshold),
        "threshold_on": threshold_on,
        "normalization": normalization,
        "n_stimuli": int(n_stimuli),
        "stimulus_ids": list(stimulus_ids),
        "vector_length": int(n_stimuli),
        "n_above_threshold": int(n_above),
        "n_hull_pixels": int(n_hull),
        "fov_pixels": int(fov),
        "hull_fov_fraction": float(n_hull / fov) if fov else float("nan"),
        "r_half_pattern_global": float(r_half_pattern),
        "r_sb_pattern_global": float(r_sb_pattern),
        "peak_pixel_r": float(peak_r),
        "mean_pixel_r": float(mean_r),
        "note": (
            "Correlation vectors have length n_stimuli (one odd/even half-mean "
            "per condition), not n_trials. r_sb_pattern_global is whole-field "
            "pattern reliability from mean(odd half-means) vs mean(even). "
            f"Official LOO mask is the naive (magenta) hull at "
            f"thr={DEFAULT_INSTALL_THRESHOLD:.2f}; "
            "cleaned hull is kept for comparison only."
        ),
    }
    if extra:
        payload.update(extra)
    if n_after_cc is not None:
        payload["n_after_cc_filter"] = int(n_after_cc)
    if min_component_pixels is not None:
        payload["min_component_pixels"] = int(min_component_pixels)
    if keep_top_n is not None:
        payload["keep_top_n"] = int(keep_top_n)
    if hull_vertices.shape[0] >= 3:
        payload["polygon_vertices"] = [
            [float(x), float(y)] for x, y in hull_vertices.tolist()
        ]
    if bbox is not None:
        x0, y0, width, height = bbox
        payload.update({"x0": x0, "y0": y0, "width": width, "height": height})
    with output_path.open("w") as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)


def install_placeholder(
    mask_path: Path,
    *,
    placeholder: Path = PLACEHOLDER_MASK,
    source_yaml: Path | None = None,
) -> Path:
    """Copy default naive hull to ``--loss-roi noise_ceiling_hull`` path.

    Also writes ``global_noise_ceiling_hull__mask.yaml`` sidecar documenting
    the source artifact. Default install threshold is
    ``DEFAULT_INSTALL_THRESHOLD`` (currently 0.90).
    """
    placeholder.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mask_path, placeholder)
    sidecar = placeholder.with_name(placeholder.name.replace("__mask.npy", "__mask.yaml"))
    if sidecar.name == placeholder.name:
        sidecar = placeholder.with_suffix(".yaml")
    # Prefer metadata from the source ROI YAML when available.
    src_meta: dict = {}
    yaml_src = source_yaml
    if yaml_src is None:
        # Convention: ...__mask.npy → ... .yaml (drop __mask)
        stem = mask_path.name
        if stem.endswith("__mask.npy"):
            yaml_src = mask_path.with_name(stem[: -len("__mask.npy")] + ".yaml")
        else:
            yaml_src = mask_path.with_suffix(".yaml")
    if yaml_src is not None and yaml_src.is_file():
        src_meta = _load_yaml(yaml_src)
    n_hull = int(src_meta.get("n_hull_pixels", np.load(placeholder).sum()))
    map_shape = list(src_meta.get("map_shape", [100, 100]))
    fov = int(map_shape[0] * map_shape[1]) if len(map_shape) == 2 else 10000
    thr = float(src_meta.get("reliability_threshold", DEFAULT_INSTALL_THRESHOLD))
    variant = str(src_meta.get("hull_variant", DEFAULT_INSTALL_VARIANT))
    repo = project_root()
    try:
        source_mask_rel = str(mask_path.resolve().relative_to(repo))
    except ValueError:
        source_mask_rel = str(mask_path.resolve())
    source_yaml_rel = None
    if yaml_src is not None and yaml_src.is_file():
        try:
            source_yaml_rel = str(yaml_src.resolve().relative_to(repo))
        except ValueError:
            source_yaml_rel = str(yaml_src.resolve())
    payload = {
        "roi_id": "global_noise_ceiling_hull",
        "status": "official",
        "role": "loss_roi_noise_ceiling_hull",
        "mask_npy": placeholder.name,
        "source": f"{variant} across-condition hull (thr={thr:.2f})",
        "source_mask": source_mask_rel,
        "source_yaml": source_yaml_rel,
        "method": "noise_ceiling_across_condition_split_half_convex_hull",
        "hull_variant": variant,
        "window_id": src_meta.get("window_id", "win_0035_0042"),
        "reliability_threshold": thr,
        "threshold_on": src_meta.get("threshold_on", "r"),
        "normalization": src_meta.get("normalization", "none"),
        "map_shape": map_shape,
        "n_hull_pixels": n_hull,
        "fov_pixels": fov,
        "hull_fov_fraction": float(n_hull / fov) if fov else float("nan"),
        "n_stimuli": src_meta.get("n_stimuli"),
        "note": (
            "Official --loss-roi noise_ceiling_hull mask. Default install is "
            "the naive (magenta) convex hull of all pixels with across-condition "
            f"split-half r >= {thr:.2f} on "
            f"{src_meta.get('window_id', 'win_0035_0042')} "
            f"(normalization={src_meta.get('normalization', 'none')}). "
            f"Copied from the across_condition "
            f"{variant}_hull thr{thr:.2f} artifact."
        ),
    }
    with sidecar.open("w") as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)
    return placeholder


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Across-condition split-half reliability map and convex-hull ROI "
            "(vector length = n_stimuli)."
        )
    )
    parser.add_argument(
        "--window",
        type=Path,
        default=DEFAULT_WINDOW,
        help=(
            "ROI-creation window YAML (independent of LOO/analysis window; "
            "default: evoked_35_46 / raw win_0035_0046, frames 35–45)."
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument(
        "--stimulus-source",
        choices=("pairs", "inventory"),
        default="inventory",
        help=(
            "pairs: every non-blank stimulus_id in the current encoding pairs (cannot go stale when stimuli are "
            "relabelled); inventory: the ids in --inventory (the August build; default)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE,
        help="Output root (default: this across_condition/ directory).",
    )
    parser.add_argument(
        "--stimuli",
        nargs="*",
        default=None,
        help="Optional subset of stimulus_id values.",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=None,
        help=f"Threshold sweep (default: {list(DEFAULT_THRESHOLDS)}).",
    )
    parser.add_argument(
        "--default-threshold",
        type=float,
        default=DEFAULT_INSTALL_THRESHOLD,
        help=(
            "Threshold whose mask is copied to the noise_ceiling_hull "
            f"placeholder (default {DEFAULT_INSTALL_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--default-variant",
        choices=("cleaned", "naive"),
        default=DEFAULT_INSTALL_VARIANT,
        help=(
            "Which hull variant to install as placeholder "
            f"(default {DEFAULT_INSTALL_VARIANT})."
        ),
    )
    parser.add_argument(
        "--min-component-pixels",
        type=int,
        default=DEFAULT_MIN_COMPONENT_PIXELS,
        help=(
            "Min CC area for cleaned hull "
            f"(default {DEFAULT_MIN_COMPONENT_PIXELS})."
        ),
    )
    parser.add_argument(
        "--keep-top-n",
        type=int,
        default=DEFAULT_KEEP_TOP_N,
        help=(
            "Keep largest N CCs after min-area for cleaned hull "
            f"(default {DEFAULT_KEEP_TOP_N}; 0 = all)."
        ),
    )
    parser.add_argument(
        "--threshold-on",
        choices=("r", "r_sb"),
        default="r",
        help="Threshold raw split-half r or Spearman-Brown map (default: r).",
    )
    parser.add_argument(
        "--sb-map",
        action="store_true",
        help="Plot Spearman-Brown corrected map in figures (display only).",
    )
    parser.add_argument(
        "--skip-placeholder",
        action="store_true",
        help="Do not copy default mask to global_noise_ceiling_hull__mask.npy.",
    )
    parser.add_argument(
        "--session-register-root",
        type=str,
        default=None,
        help=(
            "Opt-in: warp each trial map onto the anchor camera using the "
            "session transforms under this root (Data/... ok), exactly as the "
            "Schira encoding pipeline warps targets. Default: off (no warp)."
        ),
    )
    parser.add_argument(
        "--anchor-session",
        type=str,
        default=None,
        help=f"Anchor session (default: anchor_session in {SCHIRA_CONFIG.name}).",
    )
    parser.add_argument(
        "--exclude-sessions",
        nargs="*",
        default=None,
        help=(
            "Sessions (pairs.date) left out entirely. Default: exclude_sessions in "
            f"{SCHIRA_CONFIG.name} when --session-register-root is given, else none."
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help=(
            "Suffix for all output names (e.g. reg-raw-rigid). Required with "
            "--session-register-root."
        ),
    )
    args = parser.parse_args()
    register_root: Path | None = None
    if args.session_register_root is not None:
        if not args.output_tag:
            parser.error("--session-register-root requires --output-tag")
        if not args.skip_placeholder:
            parser.error(
                "--session-register-root requires --skip-placeholder "
                "(the official mask is never installed from a registered run)"
            )
        register_root = resolve_output_root(args.session_register_root)
        if not register_root.is_dir():
            parser.error(f"session register root not found: {register_root}")
    tag = f"__{args.output_tag}" if args.output_tag else ""

    keep_top_n: int | None
    if int(args.keep_top_n) <= 0:
        keep_top_n = None
    else:
        keep_top_n = int(args.keep_top_n)
    min_cc = int(args.min_component_pixels)

    repo = project_root()
    cfg = _load_yaml(args.config)
    cfg.update(_load_yaml(args.window))
    spatial_size = tuple(int(x) for x in cfg["spatial_size"])
    window_id = cfg.get("window_id") or (
        f"win_{cfg['start_frame']:04d}_{cfg['end_frame']:04d}"
    )
    normalization = str(cfg.get("normalization", "none"))
    thresholds = (
        tuple(float(t) for t in args.thresholds)
        if args.thresholds is not None
        else DEFAULT_THRESHOLDS
    )

    pairs = load_pairs(cfg, repo)
    excluded_sessions = (
        list(args.exclude_sessions)
        if args.exclude_sessions is not None
        else (list(_load_yaml(SCHIRA_CONFIG).get("exclude_sessions") or []) if register_root is not None else [])
    )
    if excluded_sessions:
        n0 = len(pairs)
        pairs = pairs[~pairs["date"].astype(str).isin(excluded_sessions)].copy()
        print(f"Excluded sessions: {excluded_sessions} ({n0 - len(pairs)} trials)")
    if args.stimulus_source == "pairs":
        blank_ids = set(blank_pairs_from_encoding(pairs)["stimulus_id"].astype(str))
        stimulus_ids = sorted(set(pairs["stimulus_id"].astype(str)) - blank_ids)
    else:
        stimulus_ids = pd.read_csv(args.inventory)["stimulus_id"].tolist()
        missing = sorted(set(stimulus_ids) - set(pairs["stimulus_id"].astype(str)))
        if missing:
            print(f"WARNING: {len(missing)} inventory stimulus ids are not in the current pairs (skipped): {missing}")
    if args.stimuli:
        stimulus_ids = [s for s in stimulus_ids if s in set(args.stimuli)]
    print(f"Stimuli ({args.stimulus_source}): {len(stimulus_ids)}")
    session_transforms: dict | None = None
    registration_meta: dict = {}
    if register_root is not None:
        schira_cfg = _load_yaml(SCHIRA_CONFIG)
        anchor = str(args.anchor_session or schira_cfg["anchor_session"])
        monkey = str(cfg["monkey"])
        used = pairs[pairs["stimulus_id"].isin(stimulus_ids)]
        sessions = sorted(used["date"].astype(str).unique())
        session_transforms = {
            sess: load_session_transform(
                session=sess,
                anchor_session=anchor,
                monkey=monkey,
                register_root=register_root,
            )
            for sess in sessions
        }
        n_ident = sum(t is None for t in session_transforms.values())
        print(
            f"Registration: root={register_root}  anchor={anchor}  "
            f"sessions={len(sessions)}  warped={len(sessions) - n_ident}  "
            f"identity={n_ident}"
        )
        try:
            root_rel = str(register_root.relative_to(resolve_output_root("Data")))
            root_rel = f"Data/{root_rel}"
        except ValueError:
            root_rel = str(register_root)
        registration_meta = {
            "session_registration": {
                "session_register_root": root_rel,
                "anchor_session": anchor,
                "warp_function": "src.schira_encoding.targets.warp_target_to_anchor",
                "warp_order": 1,
                "warp_cval": "nan",
                "warped_unit": "per-trial window-mean map (before odd/even means)",
                "sessions_excluded": excluded_sessions,
                "sessions_warped": [
                    s for s, t in session_transforms.items() if t is not None
                ],
                "sessions_identity": [
                    s for s, t in session_transforms.items() if t is None
                ],
            }
        }
        fig_dir = args.output_dir / "figures" / "registered" / f"{window_id}{tag}"
    else:
        fig_dir = args.output_dir / "figures" / f"{window_id}{tag}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rois_dir = args.output_dir / "rois"
    rois_dir.mkdir(parents=True, exist_ok=True)

    odd_stack, even_stack, used_ids, trial_rows = build_across_condition_half_stacks(
        pairs,
        stimulus_ids,
        repo=repo,
        cfg=cfg,
        spatial_size=spatial_size,
        unit_col="stimulus_id",
        session_transforms=session_transforms,
    )
    if session_transforms is not None:
        cover = np.isfinite(odd_stack) & np.isfinite(even_stack)
        n_cov = cover.sum(axis=0)
        print(
            "Coverage after warp (pixels finite in odd&even half-means): "
            f"all {odd_stack.shape[0]} stimuli={int((n_cov == odd_stack.shape[0]).sum())}  "
            f">=1={int((n_cov > 0).sum())}  none={int((n_cov == 0).sum())}"
        )
    n_stimuli = int(odd_stack.shape[0])
    assert even_stack.shape == odd_stack.shape

    r_map = pixel_correlate_stacks(odd_stack, even_stack)
    r_sb_map = spearman_brown_map(r_map)
    r_half_pattern, r_sb_pattern = global_pattern_r(odd_stack, even_stack)
    grand_mean = np.nanmean(
        np.concatenate([odd_stack, even_stack], axis=0), axis=0
    ).astype(np.float32)

    finite = r_map[np.isfinite(r_map)]
    peak_r = float(np.nanmax(finite)) if finite.size else float("nan")
    mean_r = float(np.nanmean(finite)) if finite.size else float("nan")
    h, w = spatial_size
    fov = h * w

    print(
        f"\nAcross-condition reliability: n_stimuli={n_stimuli} "
        f"(vector length={n_stimuli})  "
        f"pattern r_half={r_half_pattern:.4f}  r_sb={r_sb_pattern:.4f}  "
        f"peak pixel r={peak_r:.4f}  mean pixel r={mean_r:.4f}"
    )

    if session_transforms is not None:
        cov_path = rois_dir / f"across_condition_coverage__{window_id}{tag}.npy"
        np.save(cov_path, n_cov.astype(np.int16))
        registration_meta["session_registration"]["coverage_npy"] = cov_path.name
        registration_meta["session_registration"]["n_pixels_all_stimuli_finite"] = int(
            (n_cov == n_stimuli).sum()
        )
    r_map_path = rois_dir / f"across_condition_r_map__{window_id}{tag}.npy"
    np.save(r_map_path, r_map.astype(np.float32))
    r_sb_path = rois_dir / f"across_condition_r_sb_map__{window_id}{tag}.npy"
    np.save(r_sb_path, r_sb_map.astype(np.float32))

    overview_path = fig_dir / "across_condition__reliability_map.png"
    plot_overview(
        r_map=r_map,
        grand_mean=grand_mean,
        r_half_pattern=r_half_pattern,
        r_sb_pattern=r_sb_pattern,
        n_stimuli=n_stimuli,
        peak_r=peak_r,
        mean_r=mean_r,
        output_path=overview_path,
        use_sb_map=args.sb_map,
    )
    print(f"Overview figure -> {overview_path}")

    thr_map = r_sb_map if args.threshold_on == "r_sb" else r_map
    rows: list[dict] = []
    default_mask_path: Path | None = None
    default_thr = float(args.default_threshold)
    default_variant = str(args.default_variant)

    for thr in thresholds:
        hull = cleaned_hull_from_r_map(
            thr_map,
            threshold=float(thr),
            min_component_pixels=min_cc,
            keep_top_n=keep_top_n,
        )
        n_above = int(hull["n_above"])
        n_after_cc = int(hull["n_after_cc"])
        n_hull_naive = int(hull["n_hull_naive"])
        n_hull_clean = int(hull["n_hull_clean"])
        fov_naive = float(n_hull_naive / fov) if fov else float("nan")
        fov_clean = float(n_hull_clean / fov) if fov else float("nan")
        thr_tag = f"{thr:.2f}"
        thr_is_default = abs(float(thr) - default_thr) < 1e-9

        fig_path = fig_dir / f"across_condition__reliability_hull_thr{thr_tag}.png"
        plot_hull_figure(
            r_map=r_map,
            cleaned_seeds=hull["cleaned_seeds"],
            cleaned_hull_vertices=hull["hull_clean"],
            naive_hull_vertices=hull["hull_naive"],
            threshold=float(thr),
            min_component_pixels=min_cc,
            n_above=n_above,
            n_after_cc=n_after_cc,
            n_hull_cleaned=n_hull_clean,
            n_hull_naive=n_hull_naive,
            r_half_pattern=r_half_pattern,
            r_sb_pattern=r_sb_pattern,
            n_stimuli=n_stimuli,
            peak_r=peak_r,
            mean_r=mean_r,
            output_path=fig_path,
            use_sb_map=args.sb_map,
            threshold_on=args.threshold_on,
        )

        for variant, mask, hull_verts, n_hull, n_cc in (
            ("naive", hull["mask_naive"], hull["hull_naive"], n_hull_naive, None),
            (
                "cleaned",
                hull["mask_clean"],
                hull["hull_clean"],
                n_hull_clean,
                n_after_cc,
            ),
        ):
            roi_stem = (
                f"global_across_condition_{variant}_hull__{window_id}__thr{thr_tag}"
                f"{tag}"
            )
            mask_path = rois_dir / f"{roi_stem}__mask.npy"
            np.save(mask_path, mask.astype(np.uint8))
            yaml_path = rois_dir / f"{roi_stem}.yaml"
            is_default = thr_is_default and variant == default_variant
            save_roi_yaml(
                output_path=yaml_path,
                mask_path=mask_path,
                map_shape=spatial_size,
                window_id=window_id,
                threshold=float(thr),
                threshold_on=args.threshold_on,
                hull_variant=variant,
                hull_vertices=hull_verts,
                bbox=mask_to_bbox(mask),
                n_above=n_above,
                n_after_cc=n_cc,
                n_hull=n_hull,
                n_stimuli=n_stimuli,
                stimulus_ids=used_ids,
                r_half_pattern=r_half_pattern,
                r_sb_pattern=r_sb_pattern,
                peak_r=peak_r,
                mean_r=mean_r,
                normalization=normalization,
                min_component_pixels=min_cc if variant == "cleaned" else None,
                keep_top_n=keep_top_n if variant == "cleaned" else None,
                is_default=is_default,
                roi_tag=tag,
                extra=registration_meta,
            )
            if is_default:
                default_mask_path = mask_path

        rows.append(
            {
                "threshold": float(thr),
                "threshold_on": args.threshold_on,
                "n_above": n_above,
                "n_after_cc": n_after_cc,
                "n_hull_naive": n_hull_naive,
                "fov_frac_naive": fov_naive,
                "n_hull_cleaned": n_hull_clean,
                "fov_frac_cleaned": fov_clean,
                "min_component_pixels": min_cc,
                "keep_top_n": keep_top_n if keep_top_n is not None else 0,
                "r_half_pattern": float(r_half_pattern),
                "r_sb_pattern": float(r_sb_pattern),
                "peak_pixel_r": peak_r,
                "mean_pixel_r": mean_r,
                "n_stimuli": n_stimuli,
                "is_default_thr": thr_is_default,
                "figure": fig_path.name,
            }
        )
        print(
            f"  thr={thr:.2f}  n_above={n_above}  n_after_cc={n_after_cc}  "
            f"n_hull_clean={n_hull_clean} ({100.0 * fov_clean:.1f}% FOV)  "
            f"naive={n_hull_naive} ({100.0 * fov_naive:.1f}%)  "
            f"-> {fig_path.name}"
        )

    cmp_path = (
        args.output_dir / f"across_condition_threshold_comparison__{window_id}{tag}.csv"
    )
    pd.DataFrame(rows).to_csv(cmp_path, index=False)
    print(f"Wrote threshold comparison -> {cmp_path}")

    stim_csv = args.output_dir / f"across_condition_stimuli__{window_id}{tag}.csv"
    pd.DataFrame(trial_rows).to_csv(stim_csv, index=False)

    summary = {
        "method": "noise_ceiling_across_condition_split_half_convex_hull",
        "window_id": window_id,
        "normalization": normalization,
        "n_stimuli": n_stimuli,
        "vector_length": n_stimuli,
        "stimulus_ids": used_ids,
        "r_half_pattern_global": float(r_half_pattern),
        "r_sb_pattern_global": float(r_sb_pattern),
        "peak_pixel_r": peak_r,
        "mean_pixel_r": mean_r,
        "default_threshold": default_thr,
        "default_variant": default_variant,
        "min_component_pixels": min_cc,
        "keep_top_n": keep_top_n if keep_top_n is not None else 0,
        "threshold_on": args.threshold_on,
        "r_map_npy": r_map_path.name,
        "r_sb_map_npy": r_sb_path.name,
        "placeholder_mask": str(
            PLACEHOLDER_MASK.relative_to(repo)
        ),
        **registration_meta,
    }
    summary_path = args.output_dir / f"across_condition_summary__{window_id}{tag}.yaml"
    with summary_path.open("w") as f:
        yaml.safe_dump(summary, f, sort_keys=False, default_flow_style=False)
    print(f"Wrote summary -> {summary_path}")

    if not args.skip_placeholder:
        if default_mask_path is None or not default_mask_path.is_file():
            # Closest threshold with a non-empty cleaned (or requested) hull.
            key_n = (
                "n_hull_cleaned"
                if default_variant == "cleaned"
                else "n_hull_naive"
            )
            candidates = [r for r in rows if int(r[key_n]) > 0]
            if not candidates:
                candidates = list(rows)
            best = min(
                candidates,
                key=lambda r: abs(float(r["threshold"]) - default_thr),
            )
            thr_tag = f"{best['threshold']:.2f}"
            default_mask_path = (
                rois_dir
                / (
                    f"global_across_condition_{default_variant}_hull__"
                    f"{window_id}__thr{thr_tag}__mask.npy"
                )
            )
            print(
                f"Default thr={default_thr:.2f} ({default_variant}) missing/empty; "
                f"installing thr={best['threshold']:.2f} instead"
            )
        installed = install_placeholder(default_mask_path)
        print(f"Installed official noise_ceiling_hull mask -> {installed}")
        print(f"  (source: {default_mask_path}; variant={default_variant}, thr={default_thr:.2f})")
        print(f"  (sidecar: {installed.with_name('global_noise_ceiling_hull__mask.yaml')})")


if __name__ == "__main__":
    main()
