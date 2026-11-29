#!/usr/bin/env python3
"""Report of a saved global-channel-ridge run (no refit): see ``src/schira_encoding/report.py``.

Writes into the run folder ``orig_vs_pred.png`` (stimulus pixels of the measured and predicted mean on the brain
image), ``metrics.png`` (pixel-r maps, per-stimulus spatial r, summary numbers), ``summary.json``,
``per_stimulus.csv``, ``maps.npz``, ``channel_weights.csv`` and ``top_channels.png`` (the most influential channels:
what they detect in the image and what they add on the brain). Scripts 20 and 21 call it at the end; run it by hand to redo a report.

Example::

  scripts/py scripts/28_run_report.py \
    --run-dir experiments/schira_and_reg_revised/vgg16_imagenet_block2__anchor-100718a/leave_stimulus_out
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.paths import project_root
from src.schira_encoding.report import make_run_report


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=repo / "configs/schira_encoding/default.yaml")
    ap.add_argument("--spread-px", type=int, default=6,
                    help="camera pixels added around the stimulus footprint (cortical spread)")
    args = ap.parse_args()
    for run in args.run_dir:
        make_run_report(run if run.is_absolute() else repo / run, args.config, repo, spread_px=args.spread_px)


if __name__ == "__main__":
    main()
