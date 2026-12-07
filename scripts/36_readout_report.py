#!/usr/bin/env python3
"""Shared report of readout-comparison runs (script 35): see ``src/evaluation/readout_report.py``.

One run: (re)writes its summary.json, per_stimulus.csv, maps.npz and metrics.png.
Several runs with ``--out``: also comparison.csv and comparison.png in ``--out``.

Example::

  scripts/py scripts/36_readout_report.py --run-dir RUN_GLOBAL RUN_LOCAL RUN_FLAT --out OUT_DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.readout_report import compare_runs, report_run
from src.paths import project_root


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    runs = [r if r.is_absolute() else repo / r for r in args.run_dir]
    for r in runs:
        report_run(r)
    if args.out is not None:
        compare_runs(runs, args.out if args.out.is_absolute() else repo / args.out)


if __name__ == "__main__":
    main()
