import json
import math

import pytest

from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.experience import ExperienceStore
from elt_rlvr.local_tasks import make_task
from elt_rlvr.local_train import execution_reward, relative_advantages, validation_accepts
from elt_rlvr.warehouse import DuckDBWarehouse


@pytest.mark.parametrize("allow_reasoning,expected_errors", [(True, 0), (False, 1)])
def test_teacher_reasoning_is_separated_from_actual_tool_json(tmp_path, allow_reasoning, expected_errors):
    from types import SimpleNamespace
    from elt_rlvr.local_train import collect, close
    class ReasoningFixturePolicy:
        torch = SimpleNamespace(manual_seed=lambda _: None)
        def generate(self, episodes, **kwargs):
            text = 'Check the task carefully. </think> {"tool":"inspect","args":{}}'
            return [([11], [22], text, True) for _ in episodes]
    episodes, rows = collect(ReasoningFixturePolicy(), [make_task(11, 'train')],
                             tmp_path, max_turns=1, allow_reasoning=allow_reasoning)
    try:
        assert rows[0]['errors'] == expected_errors
        assert '</think>' in episodes[0].messages[2]['content']
    finally:
        close(episodes)


def solve(task, *, wrong_filter_order=False):
    e=ELTEnvironment(task,DuckDBWarehouse)
    for source in task.sources:
        e.step({'tool':'configure_load','args':{'source_id':source,'mode':'replace'}})
        e.step({'tool':'run_load','args':{'source_id':source}})
    where="WHERE status IN ('paid','refunded')" if wrong_filter_order else ''
    query=f'''CREATE TABLE customer_totals AS
    WITH ranked AS (
      SELECT *, ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY version DESC, record_id DESC) AS rn
      FROM order_events {where}
    ), amounts AS (
      SELECT customer_id, SUM(CASE WHEN status='paid' THEN amount
                                  WHEN status='refunded' THEN -amount ELSE 0 END) AS net_amount
      FROM ranked WHERE rn=1 GROUP BY customer_id
    ) SELECT c.customer_id,c.customer_name,COALESCE(a.net_amount,0) AS net_amount
      FROM customers c LEFT JOIN amounts a ON c.customer_id=a.customer_id'''
    assert 'error' not in e.step({'tool':'sql','args':{'statement':query}}).observation
    result=e.step({'tool':'submit','args':{}})
    return e,result


@pytest.mark.parametrize('seed,split',[(11,'train'),(12,'train'),(101,'validation'),(201,'test')])
def test_local_task_graded_against_independent_python_oracle(seed,split):
    e,r=solve(make_task(seed,split))
    try:
        assert r.reward==1 and e.verified_submission
        public=json.dumps(e.initial())
        assert 'client_' not in public and '"rows"' not in public and '"gold"' not in public
    finally:e.close()


def test_filter_before_latest_version_fails_execution_verifier():
    e,r=solve(make_task(11,'train'),wrong_filter_order=True)
    try:
        assert r.reward<1 and not e.verified_submission
    finally:e.close()


def test_only_successful_training_episode_changes_frozen_memory(tmp_path):
    train=make_task(11,'train');heldout=make_task(101,'validation')
    store=ExperienceStore(tmp_path/'bank.json',[train.name],heldout_tasks=[heldout.name])
    frozen=store.snapshot()
    good,_=solve(train);bad,_=solve(train,wrong_filter_order=True);validation,_=solve(heldout)
    try:
        assert store.commit_group([bad,validation],'invalid')==0
        assert store.commit_group([good],'verified')==1
        assert frozen.revision==0 and not frozen.lessons
        new=store.snapshot();assert new.revision==1 and new.lessons
        assert 'client_' not in new.prompt() and 'ROW_NUMBER' not in new.prompt()
        assert store.commit_group([validation],'validation',split='validation')==0
    finally:
        good.close();bad.close();validation.close()


def test_relative_rewards_zero_constant_groups_and_finite_values():
    assert relative_advantages([.2,.2,.2])==[0,0,0]
    a=relative_advantages([0.,.5,1.]);assert abs(sum(a))<1e-8
    assert a[0]<0<a[2]
    with pytest.raises(ValueError):relative_advantages([math.nan,1])


def test_validation_rejects_either_success_or_execution_grade_regression():
    before={'successes':2,'mean_task_reward':.9}
    assert not validation_accepts(before,{'successes':1,'mean_task_reward':.95})
    assert not validation_accepts(before,{'successes':2,'mean_task_reward':.85})
    assert validation_accepts(before,{'successes':2,'mean_task_reward':.9})


def test_unsubmitted_episode_and_tool_errors_cannot_claim_task_reward():
    e=ELTEnvironment(make_task(11,'train'),DuckDBWarehouse)
    try:
        e.step({'tool':'invalid','args':{}})
        assert execution_reward(e,1)<0
    finally:e.close()


def test_policy_update_increases_probability_of_better_executed_trajectory():
    # Exercise the same optimizer code on a tiny CPU actor, without model downloads.
    import hashlib
    from types import SimpleNamespace
    from elt_rlvr.local_train import optimize
    torch=pytest.importorskip('torch')
    class TinyPolicy:
        def __init__(self):
            self.torch=torch
            self.params={'logits':torch.nn.Parameter(torch.tensor([0.,0.]))}
        def state(self):return {n:p.detach().clone() for n,p in self.params.items()}
        def parameter_digest(self):
            return hashlib.sha256(self.params['logits'].detach().numpy().tobytes()).hexdigest()
        def log_probs(self,prompt,completion):
            return self.params['logits'].log_softmax(0)[completion]
    actor=TinyPolicy()
    def episode(token,reward):
        return SimpleNamespace(reward=reward,samples=[{'prompt':[9,8,7], 'completion':[token],
            'old_log_probs':actor.log_probs([], [token]).detach().clone()}])
    episodes=[episode(0,1.),episode(1,.2)]
    result=optimize(actor,episodes,torch.optim.AdamW(actor.params.values(),lr=.01))
    assert result['optimizer_steps']==1 and result['parameter_delta_l2']>0
    assert actor.params['logits'][0]>actor.params['logits'][1]


def test_loading_feedback_exposes_only_tool_state_and_clears_after_load():
    from elt_rlvr.local_train import LocalELTEnvironment
    e=LocalELTEnvironment(make_task(11,'train'),DuckDBWarehouse)
    try:
        r=e.step({'tool':'configure_load','args':{'source_id':'fixture.customers','mode':'replace'}})
        assert r.observation['pending_data_loads']==['fixture.customers']
        assert r.observation['next_load_action']=={'tool':'run_load','args':{'source_id':'fixture.customers'}}
        assert 'gold' not in json.dumps(r.observation)
        r=e.step(r.observation['next_load_action'])
        assert 'next_load_action' not in r.observation and r.observation['loaded']=='fixture.customers'
    finally:e.close()
