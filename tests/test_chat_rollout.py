from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

import pytest

from elt_rlvr.chat_rollout import BackendError, ChatClient, run_episode
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.task import load_fixture
from elt_rlvr.warehouse import DuckDBWarehouse

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = json.loads((ROOT / 'fixtures/orders_actions.json').read_text())


@contextmanager
def endpoint(completions, *, status=200, redirect=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            self.send_response(307 if redirect else status)
            if redirect:
                self.send_header('Location', self.path + '/should-not-follow')
            self.end_headers()
            index = min(len(requests) - 1, len(completions) - 1)
            item = completions[index]
            self.wfile.write(json.dumps(item).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def response(action, finish='stop'):
    return {'choices': [{'message': {'content': json.dumps(action)}, 'finish_reason': finish}]}


def execute(url, tmp_path, **kwargs):
    core = ELTEnvironment(load_fixture(ROOT / 'fixtures/orders.json'), DuckDBWarehouse)
    try:
        return run_episode(core, ChatClient(url, 'protocol-fixture'), tmp_path, **kwargs)
    finally:
        core.close()


def test_http_feedback_repairs_real_sql_and_fresh_replay(tmp_path, monkeypatch):
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('https_proxy', 'http://127.0.0.1:1')
    wrong = {'tool': 'sql', 'args': {'statement': 'SELECT missing FROM absent'}}
    with endpoint([response(wrong)] + [response(a) for a in ACTIONS]) as (url, requests):
        result = execute(url, tmp_path)
    assert result['reward'] == 1
    assert result['fresh_replay_verified'] is True
    assert result['optimizer_steps'] == 0
    assert result['model_calls'] == 8
    assert 'error' in json.loads(requests[1]['messages'][-1]['content'])
    # The initial prompt contains public schemas/specification, not answer rows.
    assert 'Ada' not in json.dumps(requests[0])
    trace = json.loads((tmp_path / 'execution_trace.json').read_text())
    assert len(trace['pipeline']) == 3
    assert trace['fresh_replay_verified'] is True


def test_truncated_submit_never_executes_even_if_json_is_valid(tmp_path):
    with endpoint([response({'tool': 'submit', 'args': {}}, 'length')]
                  + [response(a) for a in ACTIONS]) as (url, requests):
        result = execute(url, tmp_path)
    assert result['reward'] == 1
    assert result['model_calls'] == 8
    assert 'error' in json.loads(requests[1]['messages'][-1]['content'])


def test_invalid_json_consumes_budget_and_yields_no_reward(tmp_path):
    bad = {'choices': [{'message': {'content': 'not json'}, 'finish_reason': 'stop'}]}
    with endpoint([bad]) as (url, requests):
        result = execute(url, tmp_path, max_turns=2)
    assert len(requests) == 2
    assert result['turns'] == 2
    assert result['reward'] == 0
    assert result['stop_reason'] == 'max_turns'
    assert result['fresh_replay_verified'] is False


def test_context_limit_makes_no_request_and_preserves_summary(tmp_path):
    with endpoint([response(ACTIONS[0])]) as (url, requests):
        result = execute(url, tmp_path, max_context_bytes=1)
    assert requests == []
    assert result['stop_reason'] == 'context_limit'
    assert result['model_calls'] == 0


def test_backend_errors_do_not_retry_or_echo_remote_body(tmp_path):
    with endpoint([{'error': 'private-credential-string'}], status=401) as (url, requests):
        with pytest.raises(BackendError, match='HTTP 401') as exc:
            execute(url, tmp_path)
    assert len(requests) == 1
    assert 'private-credential-string' not in str(exc.value)
    result = json.loads((tmp_path / 'rollout_summary.json').read_text())
    assert result['stop_reason'] == 'backend_error'
    assert result['reward'] == 0
    assert (tmp_path / 'execution_trace.json').exists()


def test_redirect_never_forwards_bearer_token():
    with endpoint([{}], redirect=True) as (url, requests):
        with pytest.raises(BackendError, match='HTTP 307'):
            ChatClient(url, 'protocol-fixture', api_key='private-test-token').complete([])
    assert len(requests) == 1


def test_response_size_and_schema_are_bounded():
    with endpoint([{'choices': 'wrong'}]) as (url, _):
        with pytest.raises(BackendError, match='schema'):
            ChatClient(url, 'protocol-fixture').complete([])
    with endpoint([response(ACTIONS[0])]) as (url, _):
        with pytest.raises(BackendError, match='byte limit'):
            ChatClient(url, 'protocol-fixture', max_response_bytes=10).complete([])


@pytest.mark.parametrize('url', ['https://user:secret@example.com/v1',
                                'https://example.com/v1?api_key=secret',
                                'file:///tmp/server'])
def test_url_does_not_accept_embedded_credentials(url):
    with pytest.raises(ValueError, match='base URL'):
        ChatClient(url, 'protocol-fixture')
