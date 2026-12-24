#!/usr/bin/env python3
"""Cache the per-trial evoked maps (full 100×100 grid, blood-vessel aligned onto the anchor camera) for the mask test.

Same data as the fit-mask hull (``compute_across_condition_reliability.py --stimulus-source pairs`` with the default
Schira config's ``session_register_root``, anchor and ``exclude_sessions``; window ``configs/windows/evoked_35_46.yaml``):
every non-blank stimulus in the encoding pairs. Trials of one stimulus are kept in trial-id order.

Writes ``cache/trials.npz``: ``y`` (n_trials, 100, 100) float32, ``stim`` (n_trials,) str, ``session`` (n_trials,) str.

Run from the repo root::

    scripts/py experiments/hull_revised/load_trials.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from experiments.noise_ceiling_roi.nc_roi_utils import (DEFAULT_CONFIG, DEFAULT_WINDOW, blank_pairs_from_encoding,
                                                        load_pairs, load_stimulus_trial_stack)
from src.paths import project_root
from src.schira_encoding.io import load_session_transform, resolve_output_root

HERE = Path(__file__).resolve().parent


def main() -> None:
    repo = project_root()
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text()) | yaml.safe_load(DEFAULT_WINDOW.read_text())
    sch = yaml.safe_load((repo / "configs/schira_encoding/default.yaml").read_text())
    spatial = tuple(int(x) for x in cfg["spatial_size"])
    pairs = load_pairs(cfg, repo)
    pairs = pairs[~pairs["date"].astype(str).isin([str(s) for s in sch.get("exclude_sessions") or []])]
    blanks = set(blank_pairs_from_encoding(pairs)["stimulus_id"].astype(str))
    ids = sorted(set(pairs["stimulus_id"].astype(str)) - blanks)
    root = resolve_output_root(sch["paths"]["session_register_root"])
    tf = {s: load_session_transform(session=s, anchor_session=str(sch["anchor_session"]), monkey=str(cfg["monkey"]),
                                    register_root=root) for s in sorted(pairs["date"].astype(str).unique())}
    ys, st, se = [], [], []
    for s in ids:
        tr = pairs[pairs["stimulus_id"].astype(str) == s].sort_values("trial_global_id")   # loader order
        y = load_stimulus_trial_stack(tr, repo=repo, cfg=cfg, spatial_size=spatial, session_transforms=tf)
        ys.append(y.astype(np.float32)); st += [s] * len(y); se += list(tr["date"].astype(str))[: len(y)]
        print(f"{s}: {len(y)} trials")
    out = HERE / "cache"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trials.npz", y=np.concatenate(ys), stim=np.array(st), session=np.array(se))
    print(f"wrote {out / 'trials.npz'} ({len(st)} trials, {len(ids)} stimuli)")


if __name__ == "__main__":
    main()
