"""The agreed settings of the model comparison (``configs/comparison/agreed.yaml``) and the check that runs follow them."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from src.paths import project_root

RUNS = Path("experiments/schira_and_reg_revised/readout_comparison/vgg16_imagenet_block2__anchor-201118a")


def load_agreed() -> dict:
    return yaml.safe_load((project_root() / "configs/comparison/agreed.yaml").read_text())


def run_folder(readout: str, test: str, prefix: str) -> Path:
    return project_root() / RUNS / f"{readout}__{prefix}-{test}"


def check_run(folder: Path, readout: str, test: str, agreed: dict) -> list[str]:
    """Everything in which one run differs from the agreed settings (empty list: it follows them)."""
    if not (folder / "summary.json").exists():
        return ["not finished"]
    p, bad = yaml.safe_load((folder / "params.yaml").read_text()), []
    for key, want in agreed["must_match"].items():
        if p.get(key) != want:
            bad.append(f"{key}: {p.get(key)!r}, agreed {want!r}")
    if readout != p.get("readout"):
        bad.append(f"readout: {p.get('readout')!r}, expected {readout!r}")
    if not str(p.get("penalty_rule")).startswith(agreed["penalty_rule_starts_with"]):
        bad.append(f"penalty rule: {str(p.get('penalty_rule'))[:40]!r}, agreed {agreed['penalty_rule_starts_with']!r}")
    if bool(p.get("whole_mask")) != (readout in agreed["whole_mask_readouts"]):
        bad.append(f"whole_mask: {p.get('whole_mask')}")
    extra = agreed["tests"][test]
    want = [extra[extra.index("--exclude-stimuli") + 1]] if "--exclude-stimuli" in extra else []
    if list(p.get("excluded_stimuli") or []) != want:
        bad.append(f"excluded_stimuli: {p.get('excluded_stimuli')}, agreed {want}")
    n = len(list((folder / "predictions").glob("*.npz")))
    if n != agreed["folds"][test]:
        bad.append(f"{n} folds, agreed {agreed['folds'][test]}")
    if datetime.fromisoformat(str(p["created_utc"])) < datetime.fromisoformat(agreed["valid_from_utc"]):
        bad.append(f"started {p['created_utc'][:16]} UTC, before the last agreed change ({agreed['valid_from_utc'][:16]} UTC)")
    return bad


def check_same_data(folders: dict[str, Path], n_v1: int) -> list[str]:
    """All models of one test: the same test trials, measured maps and average training map, on the same V1 pixels."""
    px = {m: np.load(f / "fit_pixels.npy") for m, f in folders.items()}
    v1 = np.logical_and.reduce(list(px.values()))
    if v1.sum() != n_v1:
        return [f"{v1.sum()} pixels shared by the models, agreed {n_v1}"]
    bad, ref = [], {}
    for m, folder in folders.items():
        at = v1[px[m]]
        for f in sorted((folder / "predictions").glob("*.npz")):
            z = np.load(f)
            got = dict(trials=z["trial_global_id"], measured=z["y"][:, at], average=z["y_train_mean"][at])
            first, want = ref.setdefault(f.stem, (m, got))
            for k in got:
                if got[k].shape != want[k].shape or not np.allclose(got[k], want[k], rtol=0, atol=1e-6):
                    bad.append(f"{m} and {first} differ in {k} ({f.stem})")
    return bad


def problems(prefix: str, *, finished_only: bool = True, agreed: dict | None = None) -> list[str]:
    """All mismatches of the runs with this prefix. ``finished_only``: skip runs that are not there yet."""
    agreed, out = agreed or load_agreed(), []
    if prefix != agreed["run_prefix"]:
        out.append(f"runs {prefix!r} are not the agreed ones ({agreed['run_prefix']!r})")
    for test in agreed["tests"]:
        ok = {}
        for name, readout in agreed["models"].items():
            folder = run_folder(readout, test, prefix)
            bad = check_run(folder, readout, test, agreed)
            if bad == ["not finished"]:
                if not finished_only:
                    out.append(f"{name}, {test}: not finished")
                continue
            out += [f"{name}, {test}: {b}" for b in bad]
            ok[name] = folder
        if len(ok) > 1:
            out += [f"{test}: {b}" for b in check_same_data(ok, agreed["n_v1_pixels"])]
    return out


def require_agreed(prefix: str, *, allow_old: bool = False) -> str:
    """Stop if the runs don't follow the agreed settings. ``allow_old``: only warn, and mark the output files -> suffix."""
    bad = problems(prefix)
    if not bad:
        return ""
    text = "\n  ".join(bad[:25] + ([f"... and {len(bad) - 25} more"] if len(bad) > 25 else []))
    if not allow_old:
        raise SystemExit(f"STOPPED: these runs don't follow configs/comparison/agreed.yaml:\n  {text}")
    print(f"WARNING: not the agreed settings, outputs are marked NOT-AGREED:\n  {text}")
    return "__NOT-AGREED"
