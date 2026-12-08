"""Execution-feedback rollouts through an OpenAI-compatible chat endpoint.

No Tinker dependency, model registration, hosted API calls or training is implied.
The caller explicitly selects the endpoint and owns the serving/model budget.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

from .environment import ELTEnvironment, SYSTEM_PROMPT
from .experience import ExperienceSnapshot, ExperienceStore, reads, writes
from .task import load_fixture, load_official
from .warehouse import warehouse_factory, check_warehouse_credentials


class BackendError(RuntimeError):
    """Transport failures contain no request headers or remote response body."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ChatClient:
    def __init__(self, base_url, model, *, api_key=None, timeout=60,
                 max_tokens=2048, temperature=0.0, max_response_bytes=2_000_000):
        url = urlsplit(base_url)
        if (url.scheme not in ('http', 'https') or not url.hostname
                or url.username or url.password or url.query or url.fragment):
            raise ValueError('Use an http(s) base URL without credentials, query or fragment')
        if not model or timeout <= 0 or max_tokens <= 0 or max_response_bytes <= 0:
            raise ValueError('model and positive timeout/token/response limits are required')
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError('temperature must be finite and nonnegative')
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model, self.api_key = model, api_key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.temperature, self.max_response_bytes = temperature, max_response_bytes
        # Honor the user's direct-network requirement. Never forward a bearer
        # credential to a redirect target, and never retry an ambiguous request.
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def complete(self, messages):
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        payload = {'model': self.model, 'messages': messages,
                   'max_tokens': self.max_tokens, 'temperature': self.temperature,
                   'stream': False}
        request = Request(self.url, data=json.dumps(payload).encode(), headers=headers, method='POST')
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise BackendError(f'Chat endpoint returned HTTP {exc.code}; no retry performed') from None
        except (URLError, TimeoutError, OSError):
            raise BackendError('Chat endpoint connection failed; no retry performed') from None
        if len(raw) > self.max_response_bytes:
            raise BackendError('Chat response exceeded configured byte limit')
        try:
            result = json.loads(raw)
            choice = result['choices'][0]
            content = choice['message']['content']
            finish = choice.get('finish_reason', 'stop')
            if not isinstance(content, str) or not isinstance(finish, str):
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError):
            raise BackendError('Chat endpoint returned an invalid completion schema') from None
        return content, finish


def run_episode(core, client, output, *, max_turns=64, max_context_bytes=131072,
                experience_snapshot=None):
    """Run one stateful episode. The caller owns and closes the warehouse."""
    if max_turns <= 0 or max_context_bytes <= 0:
        raise ValueError('turn and context limits must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = experience_snapshot or ExperienceSnapshot()
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT + snapshot.prompt()},
                {'role': 'user', 'content': json.dumps(core.initial(), default=str)}]
    summary = {'task': core.task.name, 'official': bool(core.task.metadata.get('official', False)),
               'backend': 'chat-completions', 'model': client.model,
               'optimizer_steps': 0, 'reward': 0.0, 'model_calls': 0,
               'stop_reason': 'max_turns', 'fresh_replay_verified': False,
               'experience_frozen_revision': snapshot.revision}
    failure = None
    try:
        for _ in range(max_turns):
            if len(json.dumps(messages).encode()) > max_context_bytes:
                summary['stop_reason'] = 'context_limit'
                break
            summary['model_calls'] += 1
            content, finish = client.complete(messages)
            messages.append({'role': 'assistant', 'content': content})
            try:
                if finish != 'stop':
                    raise ValueError('Incomplete completion')
                action = json.loads(content)
            except (ValueError, TypeError):
                # Truncated/invalid actions consume a turn and expose only the
                # core's ordinary formatting feedback, never partial execution.
                action = {'tool': 'invalid', 'args': {}}
            result = core.step(action)
            messages.append({'role': 'user', 'content': json.dumps(result.observation, default=str)})
            if result.done:
                summary.update(reward=result.reward, stop_reason='completed',
                               final_execution_metrics=result.metrics)
                if result.observation.get('error') == 'episode_limit':
                    summary['stop_reason'] = result.observation['reason']
                break
    except BackendError as exc:
        summary.update(stop_reason='backend_error', error=str(exc))
        failure = exc
    finally:
        summary['fresh_replay_verified'] = core.verified_submission
        summary['turns'] = core.steps
        core.dump(output / 'execution_trace.json')
        (output / 'messages.json').write_text(json.dumps(messages, indent=2) + '\n')
        (output / 'rollout_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if failure:
        raise failure
    return summary


def run_chat_rollout(args):
    # Validate transport and task configuration before creating cloud resources.
    client = ChatClient(args.base_url, args.model,
                        api_key=os.environ.get(args.api_key_env),
                        timeout=args.request_timeout, max_tokens=args.max_tokens,
                        temperature=args.temperature)
    if args.fixture:
        if args.destination != 'duckdb' or args.tasks:
            raise ValueError('A local fixture requires DuckDB and no official task IDs')
        task = load_fixture(args.fixture)
    else:
        if (args.destination not in ('snowflake', 'motherduck') or len(args.tasks) != 1
                or not args.benchmark_root or not args.gold_root):
            raise ValueError('Official chat rollout requires one cloud task and benchmark/gold roots')
        check_warehouse_credentials(args.destination)
        task = load_official(args.benchmark_root, args.tasks[0], args.gold_root, destination=args.destination)
    store = (ExperienceStore(args.experience_bank or Path(args.output) / 'experience_bank.json',
                             [task.name]) if args.experience_mode != 'off' else None)
    snapshot = (store.snapshot(limit=args.experience_limit)
                if store and reads(args.experience_mode) else ExperienceSnapshot())
    factory = warehouse_factory(args.destination)
    core = ELTEnvironment(task, factory, max_steps=args.max_turns)
    try:
        summary = run_episode(core, client, args.output, max_turns=args.max_turns,
                              max_context_bytes=args.max_context_bytes,
                              experience_snapshot=snapshot)
        if store and writes(args.experience_mode):
            summary['experience_verified_admissions'] = store.commit_group([core], uuid4().hex)
            (Path(args.output) / 'rollout_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary))
    finally:
        core.close()
