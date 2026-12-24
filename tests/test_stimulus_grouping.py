"""Contrast grouping: all variants of a shape are held out together; without grouping nothing changes."""
import pandas as pd
import pytest

from src.loo.folds import build_protocol_b_folds
from src.stimuli.identity import attach_stimulus_ids, group_stimulus_id


def _pairs():
    rows = [("s1", "c1", "black", "filled_circle", 0.3), ("s1", "c2", "white", "filled_circle", 0.3),
            ("s2", "c1", "white", "filled_circle", 0.8), ("s1", "c3", "black", "point", 0.1),
            ("s2", "c2", "white", "point", 0.1), ("s2", "c3", "black", "bar_vertical", 1.0),
            ("s2", "c4", "black", "circle_contour", 0.3)]
    df = pd.DataFrame([r for r in rows for _ in range(10)],
                      columns=["date", "condition", "color", "shape_type", "size_deg"])
    return df.assign(trial_global_id=range(len(df)), is_blank=False, monkey="m", split="train")


@pytest.mark.parametrize("sid, group", [("black_filled_circle_0.3", "filled_circle_0.3"),
                                        ("white_filled_circle_0.3", "filled_circle_0.3"),
                                        ("white_filled_circle_0.8", "filled_circle_0.8"),
                                        ("black_bar_vertical_1", "bar_vertical_1"),
                                        ("letter_A_white_1", "letter_A_1")])
def test_group_ids(sid, group):
    assert group_stimulus_id(sid, "contrast") == group
    assert group_stimulus_id(sid, "none") == sid


def test_all_variants_are_held_out_together():
    (spec, df), = build_protocol_b_folds(_pairs(), ["filled_circle_0.3"], grouping="contrast")
    test, rest = df[df.loo_split == "test"], df[df.loo_split != "test"]
    assert set(test.stimulus_variant) == {"black_filled_circle_0.3", "white_filled_circle_0.3"}
    assert len(test) == 20 and spec.leakage_ok
    assert not ((rest.shape_type == "filled_circle") & (rest.size_deg == 0.3)).any()
    assert ((rest.shape_type == "filled_circle") & (rest.size_deg == 0.8)).any()       # another size stays


def test_default_is_ungrouped():
    df = attach_stimulus_ids(_pairs())
    assert "stimulus_variant" not in df and "black_filled_circle_0.3" in set(df.stimulus_id)
    with pytest.raises(ValueError):
        group_stimulus_id("x", "nope")
