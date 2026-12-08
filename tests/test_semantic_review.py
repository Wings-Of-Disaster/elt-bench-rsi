"""Actual warehouse counterexamples for optional public-spec submission review."""
import json
from pathlib import Path
import pytest
import yaml
import sqlglot
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.protocol_guard import run_guarded_episode, _SemanticReview, _public_thresholds
from elt_rlvr.task import Task
from elt_rlvr.warehouse import DuckDBWarehouse

BAD = '''CREATE TABLE flags AS SELECT g.group_id,
 CASE WHEN COUNT(e.event_id)>0 THEN 1 ELSE 0 END AS has_more_than_2_events
 FROM groups g LEFT JOIN events e ON g.group_id=e.group_id GROUP BY g.group_id'''
GOOD = BAD.replace('COUNT(e.event_id)>0', 'COUNT(e.event_id)>2')
ID_PROBE = '''SELECT g.group_id FROM groups g LEFT JOIN flags f ON f.group_id=g.group_id
 WHERE f.group_id IS NULL OR f.group_id<>g.group_id'''
COUNT_PROBE = '''SELECT f.group_id FROM flags f LEFT JOIN events e ON e.group_id=f.group_id
 GROUP BY f.group_id,f.has_more_than_2_events
 HAVING f.has_more_than_2_events <> CASE WHEN COUNT(e.event_id)>2 THEN 1 ELSE 0 END'''

def env():
    public={'models':[{'name':'flags','columns':[
        {'name':'group_id','description':'Retain every source group, including unmatched groups.'},
        {'name':'has_more_than_2_events','description':'One if the group has more than two events, otherwise zero.'}]}]}
    task=Task('independent_group_threshold',yaml.safe_dump(public),
       {'fixture.groups':{'kind':'fixture','table':'groups','columns':['group_id'],
                           'rows':[{'group_id':i} for i in range(4)]},
        'fixture.events':{'kind':'fixture','table':'events','columns':['event_id','group_id'],
                          'rows':[{'event_id':i*10+j,'group_id':i} for i in range(4) for j in range(i)]}},
       ('flags',),{'flags':[{'group_id':i,'has_more_than_2_events':int(i>2)} for i in range(4)]}, {'official':False})
    return ELTEnvironment(task,DuckDBWarehouse,max_steps=50)

LOADS=[{'tool':tool,'args':{'source_id':source,**({'mode':'replace'} if tool=='configure_load' else {})}}
       for source in ['fixture.groups','fixture.events'] for tool in ['configure_load','run_load']]
def sql(statement):return {'tool':'sql','args':{'statement':statement}}
def submit():return {'tool':'submit','args':{}}
def plan(probe=COUNT_PROBE):
    return {'tool':'submit','args':{'semantic_review':{'phase':'plan','checks':[
        {'requirement_id':'R1','sql':ID_PROBE,'rationale':'Check every group remains in the target.'},
        {'requirement_id':'R2','sql':probe,'rationale':'Compare the target indicator with the source count and strict boundary.'}]}}}
def confirm(id_call,count_call):
    return {'tool':'submit','args':{'semantic_review':{'phase':'confirm','evidence':[
       {'requirement_id':'R1','query_call':id_call,'interpretation':'No input groups are missing.'},
       {'requirement_id':'R2','query_call':count_call,'interpretation':'No flags disagree with the measured count threshold.'}]}}}
class Client:
    model='offline-semantic-review'
    def __init__(self,actions):self.actions=iter(actions);self.messages=[]
    def complete(self,messages):self.messages=list(messages);return json.dumps(next(self.actions)),'stop'
def run(core,actions,path,**kwargs):
    return run_guarded_episode(core,Client(actions),path,max_turns=len(actions),**kwargs)


def test_default_off_preserves_original_actions_and_wrong_result(tmp_path):
    core=env();actions=[*LOADS,sql(BAD),submit()]
    try:
        result=run(core,actions,tmp_path)
        assert core.done and not core.verified_submission
        assert result['reward']<1 and 'semantic_review' not in result
        assert [row['action'] for row in core.trace]==actions
        assert core.trace[4]['action']['args']['statement']==BAD
    finally:core.close()


def test_first_submit_is_held_without_grading_or_automatic_queries(tmp_path):
    core=env();actions=[*LOADS,sql(BAD),submit()]
    # Any evaluator lookup before final authorization would raise.
    class UnreadableGold(dict):
        def __getitem__(self,key):raise AssertionError('guard read evaluator rows')
        def items(self):raise AssertionError('guard read evaluator rows')
    object.__setattr__(core.task,'gold',UnreadableGold())
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert not core.done and not core.verified_submission
        assert len(core.trace)==5 and len(core.pipeline)==3
        assert core.trace[4]['action']['args']['statement']==BAD
        events=json.loads((tmp_path/'guard_events.json').read_text())
        assert events[-1]['generated_action']==submit() and events[-1]['executed'] is False
        assert result['semantic_review']['held_submits']==1
    finally:core.close()


def test_unrelated_select_cannot_cover_requirements_or_confirm(tmp_path):
    core=env();actions=[*LOADS,sql(GOOD),submit(),plan('SELECT 1'),sql('SELECT 1'),confirm(8,9),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert not core.done and result['semantic_review']['passed_probes']==0
        events=json.loads((tmp_path/'guard_events.json').read_text())
        assert any(e['kind']=='semantic_review_rejected' for e in events)
    finally:core.close()


def test_real_violations_require_model_repair_and_fresh_checks(tmp_path):
    core=env()
    actions=[*LOADS,sql(BAD),submit(),plan(),sql(ID_PROBE),sql(COUNT_PROBE),
             confirm(8,9),sql(GOOD.replace('CREATE TABLE','CREATE OR REPLACE TABLE')),
             sql(ID_PROBE),sql(COUNT_PROBE),confirm(12,13),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert result['reward']==1 and core.verified_submission
        assert result['semantic_review']['confirmed'] and result['semantic_review']['passed_probes']==2
        assert result['semantic_review']['invalidations']==1
        # Boundary cases zero, one, two, three are exercised by real rows.
        observed=[x for x in core.trace if x['action']==sql(COUNT_PROBE)]
        assert len(observed[0]['observation']['rows'])==2
        assert observed[1]['observation']['rows']==[]
        assert [op['sql'] for op in core.pipeline if 'sql' in op]==[sqlglot.parse_one(x,read='duckdb').sql(dialect='duckdb') for x in [BAD,GOOD.replace('CREATE TABLE','CREATE OR REPLACE TABLE')]]
        generated=[a for a in actions if a['tool']=='sql']
        executed=[r['action'] for r in core.trace if r['action']['tool']=='sql']
        assert generated==executed  # Every SQL byte is the model's original action.
    finally:core.close()


def test_any_mutation_invalidates_confirmed_evidence(tmp_path):
    core=env();actions=[*LOADS,sql(GOOD),plan(),sql(ID_PROBE),sql(COUNT_PROBE),confirm(7,8),
                       sql(BAD.replace('CREATE TABLE','CREATE OR REPLACE TABLE')),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert not core.done and not result['semantic_review']['confirmed']
        assert result['semantic_review']['passed_probes']==0
        assert result['semantic_review']['invalidations']==1
    finally:core.close()


def test_executable_probe_and_current_call_ids_are_both_required(tmp_path):
    core=env();actions=[*LOADS,sql(GOOD),plan(),sql(ID_PROBE),sql(COUNT_PROBE),confirm(999,8),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert result['semantic_review']['passed_probes']==2
        assert not result['semantic_review']['confirmed'] and not core.done
    finally:core.close()


@pytest.mark.parametrize('replacement',[
    'SELECT 1',
    COUNT_PROBE.replace('COUNT(e.event_id)>2','COUNT(e.event_id)>=2'),
    'CREATE TABLE extra AS SELECT * FROM flags',
    COUNT_PROBE+'; SELECT 1',
    COUNT_PROBE+' LIMIT 0',
    COUNT_PROBE+' OFFSET 100',
    COUNT_PROBE+' AND FALSE',
])
def test_plan_rejects_unscoped_wrong_boundary_or_mutating_queries(replacement):
    core=env()
    try:
        review=_SemanticReview(core.initial(),[])
        feedback=review.intercept(plan(replacement),1)
        assert feedback['semantic_review']['submission_held'] is True
        assert not review.plan
    finally:core.close()


def test_public_thresholds_respect_negation_and_numeric_words():
    assert _public_thresholds('has_more_than_2_events')==[('GT',2)]
    assert _public_thresholds('no more than two events')==[('LTE',2)]
    assert _public_thresholds('at least three events')==[('GTE',3)]


def test_incremental_plans_still_require_all_public_columns(tmp_path):
    core=env();first=plan();first['args']['semantic_review']['checks']=first['args']['semantic_review']['checks'][:1]
    actions=[*LOADS,sql(GOOD),first,sql(ID_PROBE),confirm(7,999),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert result['semantic_review']['passed_probes']==1
        assert not result['semantic_review']['confirmed'] and not core.done
    finally:core.close()


def test_unused_aggregate_does_not_validate_unrelated_empty_query():
    core=env()
    try:
        query='WITH ignored AS (SELECT COUNT(*) AS n FROM events HAVING COUNT(*)>2) SELECT f.group_id FROM flags f JOIN groups g ON g.group_id=f.group_id WHERE f.has_more_than_2_events IS NULL'
        review=_SemanticReview(core.initial(),[]);feedback=review.intercept(plan(query),1)
        assert feedback['semantic_review']['submission_held']
        assert not review.plan
    finally:core.close()


def test_cte_aggregate_lineage_can_support_scoped_boundary_check():
    core=env()
    try:
        query='WITH counts AS (SELECT group_id,COUNT(*) AS n FROM events GROUP BY group_id) SELECT f.group_id FROM flags f LEFT JOIN counts c ON c.group_id=f.group_id WHERE f.has_more_than_2_events <> CASE WHEN COALESCE(c.n,0)>2 THEN 1 ELSE 0 END'
        review=_SemanticReview(core.initial(),[]);feedback=review.intercept(plan(query),1)
        assert feedback['semantic_review']['plan_accepted']
    finally:core.close()


def test_cte_and_outer_alias_reuse_has_correct_scope_and_real_evidence(tmp_path):
    core=env()
    query='WITH expected AS (SELECT e.group_id,COUNT(*) AS n FROM events e GROUP BY e.group_id) SELECT e.group_id FROM flags e LEFT JOIN expected x ON x.group_id=e.group_id WHERE e.has_more_than_2_events <> CASE WHEN COALESCE(x.n,0)>2 THEN 1 ELSE 0 END'
    actions=[*LOADS,sql(GOOD),plan(query),sql(ID_PROBE),sql(query),confirm(7,8),submit()]
    try:
        result=run(core,actions,tmp_path,semantic_review=True)
        assert result['reward']==1 and core.verified_submission
        assert result['semantic_review']['passed_probes']==2
        assert result['semantic_review']['confirmed']
    finally:core.close()


def test_plain_instruction_count_boundary_accepts_declared_output_columns():
    core=env()
    try:
        object.__setattr__(core.task,'instruction','Create flags for each group with has_more_than_2_events indicating whether the count is more than two events.')
        review=_SemanticReview(core.initial(),[])
        action={'tool':'submit','args':{'semantic_review':{'phase':'plan','checks':[{'requirement_id':'R1','output_columns':['has_more_than_2_events'],'sql':COUNT_PROBE,'rationale':'Compare the target flag with the source count at the strict boundary.'}]}}}
        feedback=review.intercept(action,1)
        assert feedback['semantic_review']['plan_accepted']
        assert review.requirements['R1']['scope']=='public_target_instruction'
    finally:core.close()
