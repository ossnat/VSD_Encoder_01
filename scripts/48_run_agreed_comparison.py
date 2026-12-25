#!/usr/bin/env python3
"""Run the model comparison with the agreed settings (configs/comparison/agreed.yaml), or check what is there.

    scripts/py scripts/48_run_agreed_comparison.py --check          # do all runs follow the agreed settings?
    scripts/py scripts/48_run_agreed_comparison.py --plan           # all rules and settings, and the runs still to do
    scripts/py scripts/48_run_agreed_comparison.py --lane heavy --approved    # run them; heavy and light can run side by side

Always show the user the --plan output and wait for their OK before using --approved.

Runs that are finished and follow the settings are skipped. A folder with old settings is never overwritten: give the
agreed settings a new ``run_prefix`` instead.
"""
import argparse
import shutil
import subprocess
import sys

from src.evaluation.agreed_settings import check_run, load_agreed, problems, run_folder
from src.paths import project_root


def command(readout: str, test: str, a: dict) -> list[str]:
    r = a["run"]
    return [sys.executable, "scripts/35_run_readout_loo.py", "--readout", readout, "--config", r["config"],
            "--model-config", r["model_config"], "--feature-layer", r["feature_layer"], "--heldout", r["heldout"],
            "--run-tag", f"{a['run_prefix']}-{test}", "--penalty", r["penalty"], "--max-train-trials", str(r["max_train_trials"]),
            "--cap-only", *r["cap_only"], *(["--whole-mask"] if readout in a["whole_mask_readouts"] else []), *map(str, a["tests"][test])]


def describe(a: dict) -> str:
    """Every rule and setting of the comparison, for the user to approve before a large run."""
    m, r = a["must_match"], a["run"]
    line = lambda k, v: f"  {k:<18}{v}"
    return "\n".join([
        f"SETTINGS (configs/comparison/agreed.yaml, run prefix {a['run_prefix']})",
        line("data", f"{m['window_id']}; excluded sessions: {m['excluded_sessions'] or 'none'}"),
        line("alignment", f"{m['session_register_root']}; Schira {m['schira_set']}, anchor {m['anchor_session']}"),
        line("mask", m["loss_roi"].split("/")[-1]), line("scored", f"{a['n_v1_pixels']} V1 pixels"),
        line("features", f"{m['model_slug']} {m['feature_layer']}"),
        line("held out", f"{r['heldout']}, grouping: {m['stimulus_grouping']}"),
        line("training trials", f"at most {r['max_train_trials']} per stimulus with {' / '.join(r['cap_only'])} in its name; others all"),
        line("penalty", f"{r['penalty']}, the same rule for every model"),
        line("models", ", ".join(a["models"])), line("tests", ", ".join(f"{t} ({a['folds'][t]} folds)" for t in a["tests"])),
        "DECISIONS", *[f"  {d['date']}  {d['what']} ({d['why']})" for d in a["decisions"]], "RUNS STILL TO DO"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--plan", action="store_true")
    ap.add_argument("--lane", choices=("heavy", "light"))
    ap.add_argument("--approved", action="store_true", help="the user has seen the --plan output and said yes")
    args = ap.parse_args(); a, repo = load_agreed(), project_root()
    if args.check:
        bad = problems(a["run_prefix"], finished_only=False)
        print("\n".join(bad) if bad else f"All runs {a['run_prefix']}-* follow the agreed settings.")
        raise SystemExit(bool(bad))
    if not (args.plan or args.lane):
        ap.error("give --check, --plan or --lane")
    print(describe(a), flush=True)
    if args.lane and not args.approved:
        raise SystemExit("Not started: show the plan to the user first, then add --approved.")
    failed = 0
    for test in a["tests"]:
        for readout in a["models"].values():
            if args.lane and (readout in a["heavy_readouts"]) != (args.lane == "heavy"):
                continue
            folder = run_folder(readout, test, a["run_prefix"]); state = check_run(folder, readout, test, a)
            if not state:
                continue
            if state != ["not finished"]:
                raise SystemExit(f"{folder.name} has other settings ({'; '.join(state)}). Set a new run_prefix in agreed.yaml.")
            if args.plan:
                print(f"  {folder.name}"); continue
            cmd = command(readout, test, a); print(" ".join(cmd[1:]), flush=True)
            if subprocess.run(cmd, cwd=repo).returncode:
                failed += 1; print(f"FAILED {folder.name}", flush=True); continue
            shutil.copy(repo / "configs/comparison/agreed.yaml", folder / "agreed.yaml")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
