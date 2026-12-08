from dataclasses import replace
import pytest
import sqlglot
from sqlglot import exp
from elt_rlvr.curriculum_tasks import make_curriculum_task
from elt_rlvr.procedural_memory import rebind_pipeline
from elt_rlvr.teaching_validation import validate_teaching_pipeline


def course(task):
    source, = task.sources
    table = task.sources[source]['table']
    target, = task.targets
    return [{'load': source}, {'sql': f"CREATE TABLE {target} AS WITH r AS (SELECT *,ROW_NUMBER() OVER(PARTITION BY entity_id ORDER BY revision DESC,event_id DESC) n FROM {table}) SELECT entity_id,CASE WHEN status='paid' THEN amount WHEN status='refunded' THEN -amount ELSE 0 END net_amount FROM r WHERE n=1"}]


def test_identifier_rebinding_replays_on_independent_data():
    source = make_curriculum_task('version_status', 'train', 11)
    target = make_curriculum_task('version_status', 'train', 983)
    original = course(source)
    rebound = rebind_pipeline(source, original, target)
    assert rebound[0]['load'] == next(iter(target.sources))
    assert target.targets[0] in rebound[1]['sql']
    assert validate_teaching_pipeline(target, rebound, [target])['admitted']
    assert source.targets[0] in original[1]['sql']
    literals = lambda sql: [x.sql() for x in sqlglot.parse_one(sql).find_all(exp.Literal)]
    assert literals(original[1]['sql']) == literals(rebound[1]['sql'])


@pytest.mark.parametrize('split', ['inner_dev', 'research_dev', 'final_audit'])
def test_rebinding_rejects_heldout_tasks(split):
    train = make_curriculum_task('version_status', 'train', 11)
    heldout = make_curriculum_task('version_status', split, 12)
    with pytest.raises(ValueError, match='TRAIN'):
        rebind_pipeline(train, course(train), heldout)
    with pytest.raises(ValueError, match='TRAIN'):
        rebind_pipeline(heldout, course(heldout), train)


def test_rebinding_rejects_schema_or_family_change():
    train = make_curriculum_task('version_status', 'train', 11)
    other = make_curriculum_task('asof_boundary', 'train', 11)
    with pytest.raises(ValueError, match='Family'):
        rebind_pipeline(train, course(train), other)
    bad = replace(train, sources={k: {**v, 'columns': ['wrong']} for k,v in train.sources.items()})
    with pytest.raises(ValueError, match='Columns'):
        rebind_pipeline(train, course(train), bad)
