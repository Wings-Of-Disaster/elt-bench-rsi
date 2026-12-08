"""Training-side admission for a state-adaptive teaching pilot.

This diagnostic consumes execution receipts. It does not generate scores or
choose held-out learner states. Run it before allocating a larger experiment.
"""
from __future__ import annotations

import math

ARMS = ("00", "A0", "0B", "AB")
SKILLS = ("join_multiplicity", "asof_boundary")


def crossed_training_gate(states: list[dict], *, minimum_margin: float = 0.0, skills=SKILLS) -> dict:
    """Require opposite measured weaknesses and genuinely different best menus.

    All rows must come from the same training panel and equal intervention
    budgets. Ties admitting one common fixed menu fail the crossing test.
    """
    if len(skills) != 2 or len(set(skills)) != 2:
        raise ValueError("Two distinct skill coordinates required")
    if len(states) != 2 or not math.isfinite(minimum_margin) or minimum_margin < 0:
        raise ValueError("Two training states and a finite nonnegative margin required")
    bindings = ("parent_sha256", "panel_sha256", "tokens_per_arm", "steps_per_arm")
    for state in states:
        if state.get("split") != "train":
            raise ValueError("Only training-side outcomes may admit the pilot")
        if any(not state.get(key) for key in (*bindings, "checkpoint_sha256")):
            raise ValueError("Checkpoint, panel and intervention budget bindings required")
        if set(state.get("arms", {})) != set(ARMS):
            raise ValueError("All four actual intervention outcomes required")
        for row in [*state["arms"].values(), *state.get("probe", {}).values()]:
            n, k = row.get("count"), row.get("successes")
            if (not isinstance(n, int) or isinstance(n, bool) or n <= 0
                    or not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= n):
                raise ValueError("Execution outcomes must be integer successes/count")
        if set(state.get("probe", {})) != set(skills):
            raise ValueError("Both orthogonal skill probes required")
    if any(states[0][key] != states[1][key] for key in bindings):
        raise ValueError("States must share parent, training panel and budget")
    if states[0]["checkpoint_sha256"] == states[1]["checkpoint_sha256"]:
        raise ValueError("Two independently constructed learner checkpoints required")
    counts = {s["arms"][a]["count"] for s in states for a in ARMS}
    if len(counts) != 1:
        raise ValueError("Every intervention must evaluate the full same-size panel")
    rate = lambda row: row["successes"] / row["count"]
    weaknesses = [rate(s["probe"][skills[0]]) - rate(s["probe"][skills[1]])
                  for s in states]
    scores = [{a: rate(s["arms"][a]) for a in ARMS} for s in states]
    best_sets = [{a for a in ARMS if v[a] == max(v.values())} for v in scores]
    oracle = sum(max(v.values()) for v in scores) / 2
    fixed = max(sum(v[a] for v in scores) / 2 for a in ARMS)
    advantage = oracle - fixed
    opposite = weaknesses[0] * weaknesses[1] < 0
    common = sorted(best_sets[0] & best_sets[1])
    admitted = opposite and not common and advantage > minimum_margin
    return {"split": "train", "admitted": admitted,
            "opposite_probe_weaknesses": opposite,
            "best_menu_sets": [sorted(x) for x in best_sets],
            "common_optimal_fixed_menus": common,
            "state_oracle_score": oracle, "best_fixed_score": fixed,
            "adaptation_headroom": advantage,
            "minimum_margin": minimum_margin,
            "real_learner_updates_performed_by_diagnostic": 0}
