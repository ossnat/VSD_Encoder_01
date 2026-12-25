import copy
import importlib.util

import numpy as np
import pytest
import yaml

from src.evaluation import agreed_settings as ag
from src.paths import project_root


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Two small runs that follow the agreed settings."""
    a = copy.deepcopy(ag.load_agreed())
    a |= dict(models={"C+1": "global", "average map": "mean_map"}, tests={"new-shape": []}, folds={"new-shape": 1}, n_v1_pixels=3)
    monkeypatch.setattr(ag, "run_folder", lambda r, t, p: tmp_path / f"{r}__{p}-{t}")
    for r, px in (("global", [1, 1, 1, 0]), ("mean_map", [1, 1, 1, 1])):
        f = tmp_path / f"{r}__{a['run_prefix']}-new-shape"; (f / "predictions").mkdir(parents=True)
        params = a["must_match"] | dict(readout=r, penalty_rule="shared-loso: x", whole_mask=r == "mean_map", excluded_stimuli=[],
                                        created_utc="2099-01-01T00:00:00+00:00")
        (f / "params.yaml").write_text(yaml.safe_dump(params)); (f / "summary.json").write_text("{}")
        k = np.array(px, bool); np.save(f / "fit_pixels.npy", k)
        np.savez(f / "predictions/a.npz", trial_global_id=np.arange(2), y=np.arange(8.).reshape(2, 4)[:, k], y_train_mean=np.arange(4.)[k])
    return a, tmp_path


def change(path, **kw):
    path.write_text(yaml.safe_dump(yaml.safe_load(path.read_text()) | kw))


def test_agreed_runs_pass(runs):
    assert ag.problems(runs[0]["run_prefix"], agreed=runs[0]) == []


@pytest.mark.parametrize("kw, word", [(dict(penalty_rule="split"), "penalty rule"), (dict(penalty_rule=None), "penalty rule"),
                                      (dict(max_train_trials=None), "max_train_trials"), (dict(window_id="win_0035_0046"), "window_id"),
                                      (dict(created_utc="2026-12-01T00:00:00+00:00"), "before the last agreed change")])
def test_one_model_with_an_older_rule_is_caught(runs, kw, word):
    a, d = runs
    change(d / f"global__{a['run_prefix']}-new-shape/params.yaml", **kw)
    bad = ag.problems(a["run_prefix"], agreed=a)
    assert len(bad) == 1 and "C+1" in bad[0] and word in bad[0]


def test_different_test_data_is_caught(runs):
    a, d = runs
    f = d / f"mean_map__{a['run_prefix']}-new-shape/predictions/a.npz"; z = dict(np.load(f)); z["y"] = z["y"] + 1; np.savez(f, **z)
    assert any("differ in measured" in b for b in ag.problems(a["run_prefix"], agreed=a))


def test_run_arguments_and_checked_settings_agree():
    """The settings that build the runs and the ones the check asks for are written twice in the file: keep them equal."""
    a = ag.load_agreed()
    for k in ("heldout", "feature_layer", "max_train_trials", "cap_only"):
        assert a["run"][k] == a["must_match"][k]
    cfg = yaml.safe_load((project_root() / a["run"]["config"]).read_text())
    assert cfg["loss_roi"] == a["must_match"]["loss_roi"] and cfg["anchor_session"] == a["must_match"]["anchor_session"]
    assert a["run"]["penalty"] == a["penalty_rule_starts_with"]


def test_large_run_needs_approval(monkeypatch):
    s = importlib.util.spec_from_file_location("s46", project_root() / "scripts/48_run_agreed_comparison.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: pytest.fail("a run was started"))
    monkeypatch.setattr("sys.argv", ["x", "--lane", "light"])
    with pytest.raises(SystemExit, match="Not started"):
        m.main()
