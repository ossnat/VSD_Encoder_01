"""Which script-35 runs the model-comparison scripts (39–46) read, per anchor ("run set").

Each set names the run folder of every readout under one anchor, the encoding config those runs used (for the Schira
footprints) and the output folder under ``experiments/Model_Comparison``. Scripts take ``--run-set`` (default
``DEFAULT_SET``); the old anchor stays reproducible into its old output folder.
"""
from __future__ import annotations

from pathlib import Path

_ROOT = "experiments/schira_and_reg_revised/readout_comparison"

RUN_SETS: dict[str, dict] = {
    # until 20/12: registration onto 100718a, Schira set revised_100718; 270618b included (script-14 transform)
    "anchor-100718a": dict(
        root=f"{_ROOT}/vgg16_imagenet_block2__anchor-100718a",
        config="configs/schira_encoding/anchor_100718a.yaml",
        out="vgg16_imagenet_block2",
        runs=dict(global_="global__shapes-no1.9-trainmean", gain="gain__shapes-no1.9-trainmean",
                  local="local__shapes-chscale", flattened="flattened__shapes-chscale",
                  mean_map="mean_map__shapes-chscale", global_noletters="global__shapes-no1.9-noletters"),
    ),
    # since 20/12: registration and Schira both on 201118a; 270618b excluded (no raw blank yet)
    "anchor-201118a": dict(
        root=f"{_ROOT}/vgg16_imagenet_block2__anchor-201118a",
        config="configs/schira_encoding/default.yaml",
        out="anchor_201118a",
        runs=dict(global_="global__shapes-no1.9-trainmean", gain="gain__shapes-no1.9",
                  local="local__shapes-no1.9", flattened="flattened__shapes-no1.9",
                  mean_map="mean_map__shapes-no1.9", global_noletters="global__shapes-no1.9-noletters"),
    ),
}
DEFAULT_SET = "anchor-201118a"


def run_dir(repo: Path, run_set: str, readout: str) -> Path:
    """Run folder of ``readout`` (global, gain, local, flattened, mean_map, global_noletters) in ``run_set``."""
    s = RUN_SETS[run_set]
    key = "global_" if readout == "global" else readout
    return repo / s["root"] / s["runs"][key]


def set_config(repo: Path, run_set: str) -> Path:
    return repo / RUN_SETS[run_set]["config"]


def out_dir(repo: Path, run_set: str, sub: str = "") -> Path:
    p = repo / "experiments/Model_Comparison" / RUN_SETS[run_set]["out"]
    return p / sub if sub else p


def add_run_set_arg(ap) -> None:
    ap.add_argument("--run-set", choices=sorted(RUN_SETS), default=DEFAULT_SET,
                    help=f"which anchor's runs to read (default {DEFAULT_SET}); see src/evaluation/comparison_runs.py")
