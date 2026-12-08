"""The scores below are test fixtures, never empirical learner results."""
import copy

import pytest

from elt_rlvr.cross_weakness import crossed_training_gate


def fixtures():
    common = dict(split="train", parent_sha256="parent", panel_sha256="panel",
                  tokens_per_arm=8192, steps_per_arm=8)
    row = lambda k: {"successes": k, "count": 16}
    return [{**common, "checkpoint_sha256": "join_weak",
             "probe": {"join_multiplicity": row(1), "asof_boundary": row(15)},
             "arms": {a: row(k) for a, k in zip(("00", "A0", "0B", "AB"), (8, 14, 8, 10))}},
            {**common, "checkpoint_sha256": "asof_weak",
             "probe": {"join_multiplicity": row(15), "asof_boundary": row(1)},
             "arms": {a: row(k) for a, k in zip(("00", "A0", "0B", "AB"), (8, 8, 14, 10))}}]


def test_distinct_weaknesses_and_optima_admit():
    result = crossed_training_gate(fixtures())
    assert result["admitted"]
    assert result["adaptation_headroom"] == 3 / 16


def test_common_best_menu_and_ties_do_not_admit():
    states = fixtures()
    for s in states:
        s["arms"]["AB"]["successes"] = 14
    result = crossed_training_gate(states)
    assert not result["admitted"]
    assert result["adaptation_headroom"] == 0


def test_no_opposite_weakness_rejects():
    states = fixtures()
    states[1]["probe"] = copy.deepcopy(states[0]["probe"])
    assert not crossed_training_gate(states)["admitted"]


@pytest.mark.parametrize("field,value", [("split", "research_dev"),
    ("panel_sha256", "other_panel"), ("tokens_per_arm", 4096),
    ("parent_sha256", "other_parent"), ("checkpoint_sha256", "join_weak")])
def test_invalid_bindings_rejected(field, value):
    states = fixtures()
    states[1][field] = value
    with pytest.raises(ValueError):
        crossed_training_gate(states)


def test_partial_or_noninteger_execution_counts_rejected():
    states = fixtures()
    states[0]["arms"]["A0"]["count"] = 15
    with pytest.raises(ValueError):
        crossed_training_gate(states)
    states = fixtures()
    states[0]["arms"]["A0"]["successes"] = float("nan")
    with pytest.raises(ValueError):
        crossed_training_gate(states)
