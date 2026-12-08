from dataclasses import replace

import pytest

from elt_rlvr.curriculum_tasks import make_curriculum_task
from elt_rlvr.teaching_validation import validate_teaching_pipeline, version_contract_challenges


def pipeline(task, statement):
    source, = task.sources
    return [{"load": source}, {"sql": statement}]


@pytest.mark.parametrize("variant", ["A", "B", "ordinary"])
def test_lexicographic_program_passes_all_training_counterexamples(variant):
    task = make_curriculum_task("version_status", "train", 11, variant=variant)
    table = next(iter(task.sources.values()))["table"]
    target, = task.targets
    sql = f"""CREATE TABLE {target} AS WITH r AS (
        SELECT *,ROW_NUMBER() OVER(PARTITION BY entity_id ORDER BY revision DESC,event_id DESC) n
        FROM {table}) SELECT entity_id,
        CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END net_amount
        FROM r WHERE n=1"""
    report = validate_teaching_pipeline(task, pipeline(task, sql), version_contract_challenges(task))
    assert report["admitted"] and report["passed"] == 4


def test_joint_maximum_shortcut_passes_source_but_fails_independent_event_order():
    task = make_curriculum_task("version_status", "train", 11, variant="A")
    table = next(iter(task.sources.values()))["table"]
    target, = task.targets
    sql = f"""CREATE TABLE {target} AS SELECT entity_id,
        SUM(CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END) net_amount
        FROM {table} WHERE (entity_id,revision,event_id) IN (
        SELECT entity_id,MAX(revision),MAX(event_id) FROM {table} GROUP BY entity_id) GROUP BY entity_id"""
    source_report = validate_teaching_pipeline(task, pipeline(task, sql), [task])
    assert source_report["admitted"]
    challenges = version_contract_challenges(task)
    report = validate_teaching_pipeline(task, pipeline(task, sql), challenges)
    assert not report["admitted"]
    by_mode = {r["challenge_mode"]: r["fresh_replay_verified"] for r in report["challenges"]}
    assert by_mode["mixed_status_and_tie"] and not by_mode["independent_event_order"]
    assert task.sources != challenges[0].sources


def test_sum_all_revisions_shortcut_fails_mixed_status_challenge():
    task = make_curriculum_task("version_status", "train", 12, variant="B")
    table = next(iter(task.sources.values()))["table"]
    target, = task.targets
    sql = f"""CREATE TABLE {target} AS SELECT entity_id,
        SUM(CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END) net_amount
        FROM {table} GROUP BY entity_id"""
    assert validate_teaching_pipeline(task, pipeline(task, sql), [task])["admitted"]
    assert not validate_teaching_pipeline(task, pipeline(task, sql), version_contract_challenges(task))["admitted"]


def test_admission_rejects_heldout_challenges_and_wrong_source_split():
    task = make_curriculum_task("version_status", "train", 11, variant="A")
    heldout = replace(task, metadata={**task.metadata, "split": "final_audit"})
    with pytest.raises(ValueError, match="held-out"):
        validate_teaching_pipeline(task, [], [heldout])
    with pytest.raises(ValueError, match="training task"):
        version_contract_challenges(heldout)
