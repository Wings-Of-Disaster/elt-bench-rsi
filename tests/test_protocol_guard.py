import json
from pathlib import Path

import pytest

from elt_rlvr.chat_rollout import run_episode
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.protocol_guard import parse_action, run_guarded_episode
from elt_rlvr.task import load_fixture
from elt_rlvr.warehouse import DuckDBWarehouse

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = json.loads((ROOT / 'fixtures/orders_actions.json').read_text())


class SequenceClient:
    model = 'protocol-fixture'

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return next(self.outputs)


def core():
    return ELTEnvironment(load_fixture(ROOT / 'fixtures/orders.json'), DuckDBWarehouse)


def test_only_object_closure_changes_and_sql_bytes_are_preserved():
    action = {'tool': 'sql', 'args': {'statement': "SELECT '{\"quoted\": 1}' AS text"}}
    encoded = json.dumps(action)
    decoded, repaired = parse_action(encoded[:-1], 'stop', repair_object_closure=True)
    assert decoded == action
    assert repaired is True
    assert parse_action(encoded, 'stop') == (action, False)


@pytest.mark.parametrize('text,finish', [
    ('{"tool":"submit","args":{}}', 'length'),
    ('{"tool":"sql","args":{"statement":"SELECT unfinished', 'stop'),
    ('{"tool":"submit","args":[]', 'stop'),
    ('{"tool":"sql","tool":"submit","args":{}}', 'stop'),
    ('{"tool":"submit","args":{}} trailing prose', 'stop'),
    ('{"tool":"submit","args":{},"extra":1}', 'stop'),
])
def test_incomplete_or_ambiguous_actions_never_execute(text, finish):
    with pytest.raises(ValueError):
        parse_action(text, finish, repair_object_closure=True)


def test_real_warehouse_reward_after_format_recovery(tmp_path):
    outputs = [(json.dumps(a)[:-1], 'stop') for a in ACTIONS]
    strict = core()
    guarded = core()
    try:
        before = run_episode(strict, SequenceClient(outputs), tmp_path / 'strict',
                             max_turns=len(outputs))
        after = run_guarded_episode(guarded, SequenceClient(outputs), tmp_path / 'guarded',
                                   max_turns=len(outputs))
        assert before['reward'] == 0
        assert after['reward'] == 1
        assert after['fresh_replay_verified'] is True
        assert after['format_repairs'] == len(ACTIONS)
        assert after['optimizer_steps'] == 0
        assert len(guarded.pipeline) == 3
    finally:
        strict.close()
        guarded.close()


def test_repeated_failed_sql_is_not_executed_again_and_can_recover(tmp_path):
    wrong = {'tool': 'sql', 'args': {'statement': 'SELECT missing FROM absent'}}
    outputs = [(json.dumps(a), 'stop') for a in [wrong, wrong, *ACTIONS]]
    env = core()
    try:
        result = run_guarded_episode(env, SequenceClient(outputs), tmp_path)
        assert result['reward'] == 1
        assert result['duplicate_sql_rejections'] == 1
        assert env.trace[0]['action'] == wrong
        assert env.trace[1]['action']['tool'] == 'invalid'
        assert 'Inspect the source values' in env.trace[1]['observation']['protocol_feedback']
        assert result['fresh_replay_verified'] is True
    finally:
        env.close()


def test_unrepaired_duplicate_loop_stops_at_bounded_calls(tmp_path):
    wrong = json.dumps({'tool': 'sql', 'args': {'statement': 'SELECT missing FROM absent'}})
    client = SequenceClient([(wrong, 'stop')] * 10)
    env = core()
    try:
        result = run_guarded_episode(env, client, tmp_path)
        assert result['stop_reason'] == 'repeated_failed_sql_limit'
        assert result['model_calls'] == 3
        assert result['reward'] == 0
        assert len(env.pipeline) == 0
    finally:
        env.close()


def test_truncated_thinking_stops_without_warehouse_action(tmp_path):
    client = SequenceClient([('<think>unfinished reasoning', 'length')])
    env = core()
    try:
        result = run_guarded_episode(env, client, tmp_path)
        assert result['stop_reason'] == 'thinking_token_limit'
        assert result['model_calls'] == 1
        assert result['turns'] == 0
        assert result['reward'] == 0
        assert env.pipeline == []
    finally:
        env.close()


def test_backend_exception_preserves_failed_summary_and_owned_cleanup(tmp_path):
    class FailingClient:
        model = 'offline-failure'

        def complete(self, messages):
            raise RuntimeError('private backend detail')

    env = core()
    try:
        with pytest.raises(RuntimeError):
            run_guarded_episode(env, FailingClient(), tmp_path)
        summary = json.loads((tmp_path / 'rollout_summary.json').read_text())
        assert summary['stop_reason'] == 'error'
        assert summary['error_type'] == 'RuntimeError'
        assert 'private backend detail' not in json.dumps(summary)
        assert summary['reward'] == 0
    finally:
        env.close()
    assert env.closed


def test_load_feedback_profiles_only_observed_source_values(tmp_path):
    env = core()
    try:
        first_load = next(i for i, action in enumerate(ACTIONS) if action['tool'] == 'run_load')
        actions = ACTIONS[:first_load + 1]
        run_guarded_episode(env, SequenceClient([(json.dumps(a), 'stop') for a in actions]),
                            tmp_path, max_turns=len(actions))
        observation = env.trace[-1]['observation']
        profile = observation['source_profile']
        frame = env.broker.extract(actions[-1]['args']['source_id'])
        assert profile['provenance'] == 'loaded_source_only'
        assert profile['rows'] == len(frame)
        assert [c['name'] for c in profile['columns']] == list(frame.columns)
        assert len(profile['sample_rows']) <= 2
        assert profile['columns'][0]['dtype'] == str(frame.dtypes.iloc[0])
        assert env.verified_submission is False
        assert not any('sql' in operation for operation in env.pipeline)
    finally:
        env.close()
