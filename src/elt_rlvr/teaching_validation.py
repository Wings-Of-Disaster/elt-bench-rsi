"""Training-only counterexamples for admitting model-generated teaching traces."""
from __future__ import annotations

import copy
from dataclasses import replace

from .curriculum_tasks import make_curriculum_task, task_digest
from .environment import ELTEnvironment
from .warehouse import DuckDBWarehouse


def version_contract_challenges(source_task):
    if source_task.metadata.get("split") != "train" or source_task.metadata.get("family") != "version_status":
        raise ValueError("Version-status training task required")
    source_id, = source_task.sources
    target, = source_task.targets
    result = []
    modes = ((104729, "mixed_status_and_tie"), (130363, "independent_event_order"),
             (155921, "entity_local_event_ids"), (196613, "duplicated_history"))
    for seed, mode in modes:
        generated = make_curriculum_task("version_status", "train", seed)
        generated_source, = generated.sources.values()
        rows = copy.deepcopy(generated_source["rows"])
        if mode == "independent_event_order":
            # Larger event IDs need not belong to larger revisions.
            for row in rows:
                row["event_id"] += 100000 - row["revision"] * 1000
        elif mode == "entity_local_event_ids":
            # Event IDs are not declared globally unique by the contract.
            for row in rows:
                row["event_id"] -= row["entity_id"] * 3 - 1
        elif mode == "duplicated_history":
            rows += copy.deepcopy(rows)
        latest = {}
        for row in rows:
            key = row["entity_id"]
            if key not in latest or (row["revision"], row["event_id"]) > (
                    latest[key]["revision"], latest[key]["event_id"]):
                latest[key] = row
        expected = [dict(entity_id=key, net_amount=row["amount"] *
                         {"paid": 1, "refunded": -1}.get(row["status"], 0))
                    for key, row in sorted(latest.items())]
        sources = copy.deepcopy(source_task.sources)
        sources[source_id]["rows"] = rows
        result.append(replace(source_task, name=f"{source_task.name}_admission_{mode}",
                              sources=sources, gold={target: expected}, metadata={
                                  **source_task.metadata, "challenge_mode": mode,
                                  "challenge_seed": seed, "source_task_sha256": task_digest(source_task)}))
    return result


def validate_teaching_pipeline(source_task, pipeline, challenges):
    """Replay the actual generated pipeline on fresh training counterexamples.

    All table aliases are preserved while fixture rows change. No handwritten
    SQL, evaluation instances or expected output rows are given to the model.
    """
    if source_task.metadata.get("split") != "train" or not challenges:
        raise ValueError("Training source and nonempty training challenge bank required")
    rows = []
    for task in challenges:
        if task.metadata.get("split") != "train":
            raise ValueError("Teaching admission cannot use held-out instances")
        if (set(task.sources) != set(source_task.sources) or task.targets != source_task.targets
                or task.metadata.get("family") != source_task.metadata.get("family")):
            raise ValueError("Challenge schema differs from source teaching contract")
        env = ELTEnvironment(task, DuckDBWarehouse)
        errors = []
        try:
            for op in pipeline:
                if set(op) == {"load"}:
                    actions = ({"tool": "configure_load", "args": {"source_id": op["load"], "mode": "replace"}},
                               {"tool": "run_load", "args": {"source_id": op["load"]}})
                elif set(op) == {"sql"}:
                    actions = ({"tool": "sql", "args": {"statement": op["sql"]}},)
                else:
                    raise ValueError("Unknown pipeline operation")
                for action in actions:
                    observed = env.step(action).observation
                    if "error" in observed:
                        errors.append(observed["error"])
                if errors:
                    break
            if not errors:
                env.step({"tool": "submit", "args": {}})
            witness = None
            if not env.verified_submission and not errors:
                # These are TRAIN fixtures only. Return one concrete failed
                # input/output example, never a reference transformation.
                target, = task.targets
                expected = task.gold[target]
                observed = env.warehouse.fetch(target).to_dict("records")
                for wanted in expected:
                    entity = wanted.get("entity_id")
                    actual = [r for r in observed if r.get("entity_id") == entity]
                    if actual != [wanted]:
                        witness = {"entity_id": entity,
                                   "input_rows": [r for source in task.sources.values()
                                                  for r in source["rows"]
                                                  if r.get("entity_id") == entity],
                                   "expected_rows": [wanted], "observed_rows": actual,
                                   "source_split": "train"}
                        break
            rows.append({"task_id": task.name, "task_sha256": task_digest(task),
                         "challenge_mode": task.metadata.get("challenge_mode"),
                         "fresh_replay_verified": env.verified_submission,
                         "execution_errors": errors, "training_witness": witness})
        finally:
            env.close()
    return {"source_task_sha256": task_digest(source_task), "challenge_count": len(rows),
            "passed": sum(r["fresh_replay_verified"] for r in rows),
            "admitted": all(r["fresh_replay_verified"] for r in rows), "challenges": rows}
