import json
from pathlib import Path
from elt_rlvr.environment import ELTEnvironment, SYSTEM_PROMPT
from elt_rlvr.local_train import LocalELTEnvironment, LOCAL_SYSTEM_PROMPT
from elt_rlvr.protocol_guard import run_guarded_episode
from elt_rlvr.protocol_transfer_tasks import make_protocol_transfer_task
from elt_rlvr.warehouse import DuckDBWarehouse


class Client:
    model = 'alignment-test'
    def __init__(self, actions): self.actions = iter(actions)
    def complete(self, messages): return json.dumps(next(self.actions)), 'stop'


def test_aligned_guard_uses_the_exact_training_prompt_and_load_observation(tmp_path):
    task = make_protocol_transfer_task('asof_boundary', 930001)
    source = next(iter(task.sources))
    action = {'tool':'configure_load', 'args':{'source_id':source,'mode':'replace'}}
    local = LocalELTEnvironment(task, DuckDBWarehouse)
    cloud_protocol = ELTEnvironment(task, DuckDBWarehouse)
    try:
        expected = local.step(action).observation
        result = run_guarded_episode(cloud_protocol, Client([action]), tmp_path/'aligned', max_turns=1,
                                     system_prompt=LOCAL_SYSTEM_PROMPT, provide_load_state=True)
        messages = json.loads((tmp_path/'aligned/messages.json').read_text())
        assert messages[0]['content'] == LOCAL_SYSTEM_PROMPT
        assert json.loads(messages[-1]['content']) == expected
        assert result['protocol'] == 'guarded-aligned-v2'
        assert cloud_protocol.pipeline == []
        assert expected['next_load_action']['args']['source_id'] == source
    finally:
        local.close();cloud_protocol.close()


def test_original_guard_protocol_default_is_preserved(tmp_path):
    task = make_protocol_transfer_task('asof_boundary', 930002)
    source = next(iter(task.sources))
    env = ELTEnvironment(task, DuckDBWarehouse)
    try:
        result = run_guarded_episode(env, Client([{'tool':'configure_load','args':{'source_id':source,'mode':'replace'}}]),tmp_path,max_turns=1)
        messages = json.loads((tmp_path/'messages.json').read_text())
        assert messages[0]['content'] == SYSTEM_PROMPT
        final_observation = json.loads(messages[-1]['content'])
        assert 'error' not in final_observation
        assert final_observation == {'configured': source}
        assert 'pending_data_loads' not in final_observation
        assert env.pipeline == []
        assert result['protocol'] == 'guarded-v1'
    finally: env.close()


def test_transfer_fixture_exposes_no_rows_or_targets_and_remains_train_only():
    task = make_protocol_transfer_task('null_predicates', 930003)
    public = task.public()
    assert task.metadata['split'] == 'train' and task.metadata['official'] is False
    assert len(task.sources) == 2
    assert all(s['kind']=='fixture' for s in task.sources.values())
    assert {s['kind'] for s in public['sources'].values()} == {'flat_files','custom_api'}
    assert all(isinstance(c,dict) and set(c)=={'column_name','column_description'} for s in public['sources'].values() for c in s['columns'])
    assert all(set(s)=={'table','kind','columns'} for s in public['sources'].values())
    assert 'gold' not in public
