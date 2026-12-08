#!/usr/bin/env python3
"""Compare opt-in protocol guards on fresh TRAIN instances, with no model updates."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from elt_rlvr.chat_rollout import run_episode
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.local_tasks import make_task
from elt_rlvr.local_train import LocalPolicy
from elt_rlvr.protocol_guard import run_guarded_episode
from elt_rlvr.warehouse import DuckDBWarehouse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[2026120701, 2026120702])
    parser.add_argument('--conditions', nargs='+', choices=['strict','profile_only','format_only','guarded','base_strict','base_profile_only'], default=['strict','guarded'])
    parser.add_argument('--family', choices=['version_status','join_multiplicity','asof_boundary','null_predicates'])
    parser.add_argument('--max-turns', type=int, default=12)
    parser.add_argument('--max-tokens', type=int, default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model_started = time.monotonic()
    policy = LocalPolicy(args.model, memory_fraction=.4, seed=127)
    if args.adapter:
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
        result = set_peft_model_state_dict(policy.model, load_peft_weights(args.adapter, device='cpu'))
        if result.unexpected_keys:
            raise ValueError('Unexpected adapter keys')
    manifest = {'started_at': datetime.now(timezone.utc).isoformat(),
                'split': 'train', 'official_data_read': False, 'optimizer_steps': 0,
                'base_model_path': args.model, 'model_variant': 'trained_adapter' if args.adapter else 'frozen_base', 'model_load_seconds': time.monotonic() - model_started, 'adapter': args.adapter, 'adapter_parameter_sha256': policy.parameter_digest(),
                'max_turns': args.max_turns, 'max_tokens': args.max_tokens,
                'same_initial_prompt_model_and_turn_token_budgets': True, 'tasks': []}
    summaries = []
    for seed in args.seeds:
        if args.family:
            from elt_rlvr.curriculum_tasks import make_curriculum_task
            task = make_curriculum_task(args.family, 'train', seed)
        else:
            task = make_task(seed, 'train')
        assert task.metadata['split'] == 'train' and not task.metadata['official']
        manifest['tasks'].append({'name': task.name, 'source_sha256': hashlib.sha256(
            json.dumps(task.sources, sort_keys=True).encode()).hexdigest()})
        for condition in args.conditions:
            use_base = condition.startswith('base_')
            protocol = condition.removeprefix('base_')
            directory = args.output / str(seed) / condition
            directory.mkdir(parents=True, exist_ok=True)

            class Client:
                model = 'local-Qwen3-8B/' + ('trained_adapter' if args.adapter and not use_base else 'frozen_base')
                calls = 0
                generation_seconds = 0
                generated_tokens = 0

                def complete(self, messages):
                    self.calls += 1
                    generation_started = time.monotonic()
                    _, tokens, content, complete = policy.generate(
                        [SimpleNamespace(messages=messages)], sample=False,
                        max_tokens=args.max_tokens, context_tokens=8192)[0]
                    self.generation_seconds += time.monotonic() - generation_started
                    self.generated_tokens += len(tokens)
                    with (directory / 'generation_costs.jsonl').open('a') as stream:
                        stream.write(json.dumps({'call': self.calls, 'tokens': len(tokens),
                                                 'complete': complete}) + '\n')
                    print(json.dumps({'seed': seed, 'condition': condition,
                                      'call': self.calls, 'tokens': len(tokens)}), flush=True)
                    return content, 'stop' if complete else 'length'

            core = ELTEnvironment(task, DuckDBWarehouse, max_steps=args.max_turns)
            try:
                run = run_episode if protocol == 'strict' else run_guarded_episode
                options = {} if protocol == 'strict' else {'provide_source_profiles': protocol != 'format_only', 'repair_object_closure': protocol != 'profile_only', 'reject_repeated_sql': protocol != 'profile_only'}
                client = Client()
                condition_started = time.monotonic()
                with policy.model.disable_adapter() if use_base else nullcontext():
                    summary = run(core, client, directory, max_turns=args.max_turns, **options)
                summary.update(wall_seconds=time.monotonic()-condition_started, model_generation_seconds=client.generation_seconds, generated_tokens=client.generated_tokens, tool_seconds=sum(row['seconds'] for row in core.trace))
                summaries.append({'seed': seed, 'condition': condition, **summary})
                (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
            finally:
                core.close()
    manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'completed': len(summaries), 'summaries': summaries}), flush=True)


if __name__ == '__main__':
    main()
