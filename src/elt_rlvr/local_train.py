"""Local, on-policy LoRA training from real ELT warehouse execution rewards.

All model calls and gradients run on the explicitly selected local device.
Only generated assistant tokens enter the policy loss. Memory is admitted from
fresh-replay-verified training episodes and frozen for each rollout group.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .environment import ELTEnvironment, SYSTEM_PROMPT, loading_observation, table_catalog_observation
from .experience import ExperienceSnapshot, ExperienceStore
from .local_tasks import make_task
from .warehouse import DuckDBWarehouse

LOCAL_SYSTEM_PROMPT = SYSTEM_PROMPT + '''
Important tool protocol details
configure_load ONLY configures a source. It does NOT load any rows.
For EACH source, call configure_load and then run_load before using its table in SQL.
An example load action is {"tool":"run_load","args":{"source_id":"the exact source ID from inspect"}}.
The sql tool accepts ONE statement. For a multi-stage transformation use one
CREATE TABLE target AS WITH ... SELECT ... statement, or send separate sql tool turns.
Do not put two statements separated by a semicolon in a single sql call.
The initial user message already contains the public task specification.
Finish by calling submit after creating every requested target table.'''


def relative_advantages(rewards):
    if not rewards or not all(math.isfinite(x) for x in rewards):
        raise ValueError('Finite nonempty rewards required')
    mean = sum(rewards) / len(rewards)
    std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** .5
    if std < 1e-8:
        return [0.0] * len(rewards)
    return [(r - mean) / max(std, 1e-6) for r in rewards]


def execution_reward(core, terminal_reward):
    """No reward for text assertions, model-selected scores, or failed episodes."""
    errors = sum('error' in step['observation'] for step in core.trace)
    grade = terminal_reward if core.done else 0.0
    return float(grade - .002 * core.steps - .02 * errors)


@dataclass
class Episode:
    core: ELTEnvironment
    messages: list
    samples: list = field(default_factory=list)
    task_reward: float = 0.0
    reward: float = 0.0
    stop: str = 'turn_limit'


class LocalELTEnvironment(ELTEnvironment):
    """Expose loading state explicitly, without supplying transformations."""
    def __init__(self, *args, source_profiles=False, provide_load_state=True, provide_table_catalog=False, **kwargs):
        self.source_profiles = source_profiles
        self.provide_load_state = provide_load_state
        self.provide_table_catalog = provide_table_catalog
        super().__init__(*args, **kwargs)

    def step(self, action):
        result = super().step(action)
        if self.source_profiles and action.get('tool') == 'run_load' and 'error' not in result.observation:
            from .protocol_guard import source_profile
            result.observation['source_profile'] = source_profile(self.broker.extract(action['args']['source_id']))
        if self.provide_load_state:
            result.observation.update(loading_observation(self))
        if self.provide_table_catalog:
            result.observation.update(table_catalog_observation(self))
        return result


class LocalPolicy:
    def __init__(self, model_path, *, memory_fraction=.28, rank=8, seed=71, report=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.utils import logging
        from peft import LoraConfig, get_peft_model
        logging.disable_progress_bar()
        torch.set_num_threads(4)
        torch.manual_seed(seed)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Set CUDA_VISIBLE_DEVICES to one selected local GPU')
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
        self.torch = torch
        self.report = report
        if report: report('tokenizer_load_start', model=model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = 'left'
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if report: report('tokenizer_loaded')
        if report: report('model_load_start')
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa')
        if report: report('model_loaded')
        if report: report('peft_setup_start')
        self.model = get_peft_model(base, LoraConfig(
            r=rank, lora_alpha=rank * 2, target_modules=['q_proj', 'v_proj'],
            lora_dropout=0.0, bias='none', task_type='CAUSAL_LM'))
        if report: report('peft_setup_complete')
        self.model.eval()  # Dropout is disabled during both rollout and scoring.
        self.model.generation_config = GenerationConfig(
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id)
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def state(self):
        return {n: p.detach().cpu().clone() for n, p in self.params.items()}

    def restore(self, state):
        with self.torch.no_grad():
            for n, p in self.params.items(): p.copy_(state[n].to(p.device))

    def parameter_digest(self):
        h = hashlib.sha256()
        for n, p in sorted(self.params.items()):
            h.update(n.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def generate(self, episodes, *, sample, max_tokens, context_tokens):
        torch = self.torch
        prompts = [self.tokenizer.apply_chat_template(
            e.messages, tokenize=True, add_generation_prompt=True, return_dict=False,
            enable_thinking=getattr(self, 'enable_thinking', False))
            for e in episodes]
        if any(len(p) > context_tokens for p in prompts):
            raise ValueError('Context limit reached')
        batch = self.tokenizer.pad({'input_ids': prompts}, padding=True, return_tensors='pt').to('cuda:0')
        generation_started = time.monotonic()
        if self.report: self.report('generation_start', batch_size=len(episodes), max_tokens=max_tokens, prompt_lengths=[len(p) for p in prompts])
        with torch.no_grad():
            output = self.model.generate(
                **batch, max_new_tokens=max_tokens, do_sample=sample,
                **({'temperature': 1.0, 'top_p': 1.0, 'top_k': 0} if sample else {}))
        results = []
        for i, prompt in enumerate(prompts):
            tokens = output[i, batch['input_ids'].shape[1]:].tolist()
            eos = self.tokenizer.eos_token_id
            complete = eos in tokens
            if complete: tokens = tokens[:tokens.index(eos)+1]
            results.append((prompt, tokens, self.tokenizer.decode(tokens, skip_special_tokens=True), complete))
        if self.report:
            elapsed = time.monotonic() - generation_started
            self.report('generation_complete', batch_size=len(episodes), elapsed_seconds=elapsed, generated_tokens=sum(len(r[1]) for r in results), tokens_per_second=sum(len(r[1]) for r in results)/max(elapsed,1e-6))
        return results

    def log_probs(self, prompt, completion):
        torch = self.torch
        ids = torch.tensor([prompt + completion], device='cuda:0')
        logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, logits_to_keep=len(completion)+1).logits[0, :-1].float()
        labels = ids[0, -len(completion):]
        return logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)


def collect(policy, tasks, output, *, snapshot=None, sample=False, max_turns=12,
            max_tokens=384, context_tokens=4096, record_log_probs=False, seed=71,
            system_suffix="", allow_reasoning=False, source_profiles=False,
            system_prompt=None, provide_load_state=True, provide_table_catalog=False):
    snapshot = snapshot or ExperienceSnapshot()
    policy.torch.manual_seed(seed)
    episodes = [Episode(LocalELTEnvironment(t, DuckDBWarehouse, max_steps=max_turns, source_profiles=source_profiles, provide_load_state=provide_load_state, provide_table_catalog=provide_table_catalog),
                        [{'role': 'system', 'content': (LOCAL_SYSTEM_PROMPT if system_prompt is None else system_prompt) + snapshot.prompt() + system_suffix},
                         {'role': 'user', 'content': json.dumps(t.public())}]) for t in tasks]
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    try:
        for turn in range(max_turns):
            active = [e for e in episodes if not e.core.done and e.stop != 'context_limit']
            if not active: break
            try:
                generated = policy.generate(active, sample=sample, max_tokens=max_tokens,
                                            context_tokens=context_tokens)
            except ValueError as exc:
                if str(exc) != 'Context limit reached': raise
                for e in active: e.stop = 'context_limit'
                break
            for e, (prompt, tokens, text, complete) in zip(active, generated, strict=True):
                old = None
                if record_log_probs:
                    with policy.torch.no_grad(): old = policy.log_probs(prompt, tokens).cpu()
                e.samples.append({'prompt': prompt, 'completion': tokens, 'old_log_probs': old})
                e.messages.append({'role': 'assistant', 'content': text})
                try:
                    if not complete: raise ValueError('Truncated response')
                    payload = text.rsplit('</think>', 1)[-1] if allow_reasoning else text
                    action = json.loads(payload.strip())
                except (ValueError, TypeError): action = {'tool': 'invalid', 'args': {}}
                result = e.core.step(action)
                e.messages.append({'role': 'user', 'content': json.dumps(result.observation, default=str)})
                if result.done:
                    e.task_reward = result.reward
                    e.stop = 'completed'
            print(json.dumps({'event':'rollout_turn','output':str(output),'turn':turn+1,
                              'active':len(active),'completed':sum(e.core.done for e in episodes)}),flush=True)
        for i, e in enumerate(episodes):
            e.reward = execution_reward(e.core, e.task_reward)
            directory = output / str(i); directory.mkdir(exist_ok=True)
            e.core.dump(directory/'execution_trace.json')
            (directory/'messages.json').write_text(json.dumps(e.messages, indent=2)+'\n')
            if record_log_probs:
                (directory/'policy_samples.json').write_text(json.dumps([
                    {'prompt_token_ids':s['prompt'],'assistant_token_ids':s['completion'],
                     'old_assistant_log_probs':s['old_log_probs'].tolist()}
                    for s in e.samples])+'\n')
        summary = [{'task':e.core.task.name,'task_reward':e.task_reward,'training_reward':e.reward,
                    'fresh_replay_verified':e.core.verified_submission,'turns':e.core.steps,
                    'errors':sum('error' in s['observation'] for s in e.core.trace),
                    'stop':e.stop,'memory_revision':snapshot.revision,'memory_lessons':len(snapshot.lessons)} for e in episodes]
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        return episodes, summary
    except BaseException:
        for e in episodes: e.core.close()
        raise


def close(episodes):
    for e in episodes: e.core.close()


def aggregate(rows):
    return {'episodes':len(rows),'successes':sum(r['fresh_replay_verified'] for r in rows),
            'success_rate':sum(r['fresh_replay_verified'] for r in rows)/len(rows),
            'mean_task_reward':sum(r['task_reward'] for r in rows)/len(rows),
            'mean_turns':sum(r['turns'] for r in rows)/len(rows),
            'tool_errors':sum(r['errors'] for r in rows)}


def validation_accepts(reference, candidate):
    return (candidate['successes'] >= reference['successes']
            and candidate['mean_task_reward'] >= reference['mean_task_reward'] - 1e-8)


def optimize(policy, episodes, optimizer, *, clip=.2):
    torch = policy.torch
    advantages = relative_advantages([e.reward for e in episodes])
    if max(map(abs, advantages)) < 1e-6:
        return {'optimizer_steps':0,'reason':'zero_group_advantage','advantages':advantages}
    before = policy.state(); before_hash = policy.parameter_digest()
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    for episode, advantage in zip(episodes, advantages, strict=True):
        for sample in episode.samples:
            lp = policy.log_probs(sample['prompt'], sample['completion'])
            old = sample['old_log_probs'].to(lp.device)
            ratio = (lp-old).clamp(-20,20).exp()
            objective = torch.minimum(ratio * advantage, ratio.clamp(1-clip,1+clip) * advantage)
            loss = -objective.mean() / len(episodes) / len(episode.samples)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite policy loss')
            loss.backward()
            loss_value += float(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(list(policy.params.values()), 1.0)
    if not torch.isfinite(norm) or float(norm) == 0: raise RuntimeError('Invalid/zero gradient')
    optimizer.step()
    delta = sum(float((p.detach().float().cpu()-before[n].float()).square().sum()) for n,p in policy.params.items())**.5
    assert delta > 0 and policy.parameter_digest() != before_hash
    return {'optimizer_steps':1,'loss':loss_value,'gradient_norm':float(norm),'parameter_delta_l2':delta,
            'parameter_hash_before':before_hash,'parameter_hash_after':policy.parameter_digest(),
            'advantages':advantages,'assistant_token_count':sum(len(s['completion']) for e in episodes for s in e.samples)}


def run(args):
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    output = Path(args.output)
    if output.exists() and any(output.iterdir()): raise ValueError('Choose a new empty run directory')
    output.mkdir(parents=True,exist_ok=True)
    train=[make_task(s,'train') for s in [11,12,13,14,15,16]]
    validation=[make_task(s,'validation') for s in [101,102]]
    test=[make_task(s,'test') for s in range(args.test_seed,args.test_seed+4)][:args.test_tasks]
    assert not ({t.name for t in train} & {t.name for t in validation+test})
    manifest={'model':args.model,'seed':args.seed,'device':os.environ.get('CUDA_VISIBLE_DEVICES'),
      'train_tasks':[t.name for t in train],'validation_tasks':[t.name for t in validation],
      'test_tasks':[t.name for t in test],'official_tasks':False,'tinker_calls':0,
      'optimizer':'AdamW LoRA; clipped group-relative policy gradient; generated assistant tokens only',
      'reward':'fresh-replay task grade - 0.002*tool turns - 0.02*execution errors',
      'memory':'fixed generic lessons selected only by successful training executions; frozen per group',
      'validation_gate':'no decrease in exact success count or mean execution grade; test excluded from gate',
      'tool_feedback':'pending configured-but-not-loaded sources are exposed with a run_load hint; no answer SQL',
      'args':vars(args)}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    started=time.monotonic();policy=LocalPolicy(args.model,seed=args.seed)
    torch=policy.torch
    optimizer=torch.optim.AdamW(policy.params.values(),lr=args.learning_rate,weight_decay=0)
    store=ExperienceStore(output/'experience_bank.json',[t.name for t in train],heldout_tasks=[t.name for t in validation+test])
    def evaluate(tasks,folder,snapshot=None,base=False):
        context=policy.model.disable_adapter() if base else __import__('contextlib').nullcontext()
        with context:
            eps,rows=collect(policy,tasks,output/folder,snapshot=snapshot,sample=False,
                             max_turns=args.max_turns,max_tokens=args.max_tokens,seed=args.seed)
        close(eps);return aggregate(rows)
    baseline_validation=evaluate(validation,'baseline_validation')
    baseline_test=evaluate(test,'baseline_test')
    best=baseline_validation.copy();rounds=[];optimizer_steps=0
    for i in range(args.groups):
        snapshot=store.snapshot()
        eps,rows=collect(policy,[train[i%len(train)]]*args.group_size,output/f'group_{i}',snapshot=snapshot,
                         sample=True,record_log_probs=True,max_turns=args.max_turns,
                         max_tokens=args.max_tokens,seed=args.seed+100+i)
        old_state=policy.state();old_optimizer=copy.deepcopy(optimizer.state_dict())
        update=optimize(policy,eps,optimizer)
        optimizer_steps+=update['optimizer_steps']
        admitted=store.commit_group([e.core for e in eps],f'local-group-{i}')
        close(eps)
        candidate=output/f'candidate_{i}';policy.model.save_pretrained(candidate)
        result={'group':i,'frozen_memory_revision':snapshot.revision,'frozen_memory_lessons':len(snapshot.lessons),
                'training':aggregate(rows),'rewards':[r['training_reward'] for r in rows],
                'update':update,'memory_admitted_episodes':admitted,'memory_revision_after':store.snapshot().revision}
        if update['optimizer_steps']:
            candidate_val=evaluate(validation,f'validation_after_{i}')
            accepted=validation_accepts(best,candidate_val)
            result.update(validation=candidate_val,accepted=accepted)
            if accepted: best=candidate_val
            else:
                policy.restore(old_state);optimizer.load_state_dict(old_optimizer)
        else: result['accepted']=False
        rounds.append(result)
        (output/'rounds.json').write_text(json.dumps(rounds,indent=2)+'\n')
        print(json.dumps({'event':'group_finished',**result}),flush=True)
        if optimizer_steps>=args.steps: break
    policy.model.save_pretrained(output/'selected_adapter')
    final_no_memory=evaluate(test,'final_test_no_memory')
    snapshot=store.snapshot()
    final_with_memory=evaluate(test,'final_test_with_memory',snapshot=snapshot)
    base_with_memory=evaluate(test,'base_test_with_memory',snapshot=snapshot,base=True)
    result={'model':args.model,'official':False,'baseline_validation':baseline_validation,
            'baseline_test':baseline_test,'selected_test_no_memory':final_no_memory,
            'selected_test_with_memory':final_with_memory,'base_test_with_memory':base_with_memory,
            'optimizer_steps':optimizer_steps,'accepted_updates':sum(bool(r['accepted']) for r in rounds),
            'memory_revision':snapshot.revision,'memory_lessons':[x[0] for x in snapshot.lessons],
            'trainable_parameters':sum(p.numel() for p in policy.params.values()),
            'peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,
            'seconds':time.monotonic()-started,'tinker_calls':0,'rounds':rounds}
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'run_finished',**result}),flush=True)
    if optimizer_steps==0: raise RuntimeError('No nonzero policy update obtained; see results')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='/root/models/Qwen3-4B-Instruct-2507')
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--groups',type=int,default=6)
    p.add_argument('--group-size',type=int,default=4)
    p.add_argument('--max-turns',type=int,default=12)
    p.add_argument('--max-tokens',type=int,default=384)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--test-tasks',type=int,choices=range(1,5),default=4)
    p.add_argument('--test-seed',type=int,default=301)
    p.add_argument('--seed',type=int,default=71)
    args=p.parse_args()
    if min(args.steps,args.groups,args.group_size,args.max_turns,args.max_tokens,args.learning_rate)<=0:
        p.error('Positive training parameters required')
    run(args)

if __name__=='__main__':main()
