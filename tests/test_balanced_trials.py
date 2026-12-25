import importlib.util

import pandas as pd

from src.paths import project_root

_s = importlib.util.spec_from_file_location("s35", project_root() / "scripts/35_run_readout_loo.py")
s35 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s35)


def test_cap_is_even_over_conditions_and_repeatable():
    big = [dict(stimulus_id="big", date=d, condition=c) for d in "ab" for c in "xyz" for _ in range(50)]
    small = [dict(stimulus_id="small", date="a", condition="x") for _ in range(36)]
    df = pd.DataFrame(big + small); df["trial_global_id"] = range(len(df))
    k = s35.balanced_trials(df, 100)
    assert k == s35.balanced_trials(df.sample(frac=1, random_state=1), 100)
    d = df[df.trial_global_id.isin(k)]
    assert d.groupby("stimulus_id").size().to_dict() == {"big": 100, "small": 36}
    assert d[d.stimulus_id == "big"].groupby(["date", "condition"]).size().between(15, 18).all()


def test_cap_only_named_stimuli():
    df = pd.DataFrame([dict(stimulus_id=s, date="a", condition="x") for s in ("filled_circle_0.3", "point_0.1", "bar_vertical_1") for _ in range(130)])
    df["trial_global_id"] = range(len(df))
    d = df[df.trial_global_id.isin(s35.balanced_trials(df, 100, ["circle", "point"]))]
    assert d.groupby("stimulus_id").size().to_dict() == {"filled_circle_0.3": 100, "point_0.1": 100, "bar_vertical_1": 130}
