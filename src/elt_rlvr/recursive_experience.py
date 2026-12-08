"""TRAIN-only admission contracts for a second-generation experience loop."""
from __future__ import annotations
import copy,random
from dataclasses import replace
from .protocol_transfer_tasks import make_protocol_transfer_task


def teacher_task(family, seed):
    task = make_protocol_transfer_task(family, seed, semantic_names=True)
    return replace(task, metadata={**task.metadata, 'variant':'ordinary', 'teacher_task':True})


def _oracle(task, sources):
    first, second = list(sources.values())
    if task.metadata['family']=='asof_boundary':
        result=[]
        for row in first['rows']:
            valid=[p for p in second['rows'] if p['product_id']==row['product_id'] and p['effective_day']<=row['ordered_day']]
            selected=max(valid,key=lambda p:(p['effective_day'],p['price_id'])) if valid else None
            result.append({'order_id':row['order_id'],'total_price':selected['unit_price']*row['quantity'] if selected else 0})
        return result
    blocked={r['blocked_user_id'] for r in second['rows'] if r['blocked_user_id'] is not None}
    result=[]
    for group in sorted({r['group_id'] for r in first['rows']}):
        eligible=[r for r in first['rows'] if r['group_id']==group and r['user_id'] not in blocked]
        result.append({'group_id':group,'member_count':len(eligible),'total_score':sum(r['score'] or 0 for r in eligible)})
    return result


def admission_challenges(task, *, bank_seed=None):
    if task.metadata.get('split')!='train': raise ValueError('TRAIN admission only')
    family=task.metadata['family'];seed=task.metadata['seed'] if bank_seed is None else bank_seed;independent=teacher_task(family,seed+10001)
    result=[replace(independent,name=task.name+'_independent',metadata={**independent.metadata,'challenge_mode':'independent_values'})]
    for mode in ('shifted_identifiers','missing_history_or_empty_group'):
        sources=copy.deepcopy(independent.sources);first,second=list(sources.values());rng=random.Random(str(seed)+mode)
        if family=='asof_boundary':
            offset=37 if bank_seed is None else rng.randint(23,89)
            for row in first['rows']:
                row['order_id']+=100;row['product_id']+=10;row['ordered_day']+=offset
            ids=list(range(901,901+len(second['rows'])));rng.shuffle(ids)
            for row,identifier in zip(second['rows'],ids):
                row['product_id']+=10;row['effective_day']+=offset;row['price_id']=identifier;row['unit_price']=rng.randint(6,99)
            if mode=='missing_history_or_empty_group':
                excluded=first['rows'][0]['product_id'];second['rows']=[r for r in second['rows'] if r['product_id']!=excluded]
                extra=copy.deepcopy(second['rows'][0]);extra.update(effective_day=999,price_id=2000,unit_price=999);second['rows'].append(extra)
        else:
            if mode=='shifted_identifiers': second['rows']=[{'blocked_user_id':3},{'blocked_user_id':9},{'blocked_user_id':None}]
            else:
                empty_group=1 if bank_seed is None else rng.choice([2,3])
                second['rows']=[{'blocked_user_id':r['user_id']} for r in first['rows'] if r['group_id']==empty_group]+[{'blocked_user_id':None}]
            for row in first['rows']:row['score']=None if row['user_id']%3==0 else rng.randint(1,40)
        expected=_oracle(task,sources)
        result.append(replace(task,name=task.name+'_'+mode,sources=sources,gold={task.targets[0]:expected},metadata={**task.metadata,'challenge_mode':mode,'admission_bank_seed':bank_seed}))
    return result


def recover_generated_episodes(folder, task, tokenizer):
    """Retokenize original saved model text; do not generate or edit any action."""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from .local_train import Episode
    folder=Path(folder);rows=json.loads((folder/'summary.json').read_text());episodes=[]
    for index,row in enumerate(rows):
        root=folder/str(index);trace=json.loads((root/'execution_trace.json').read_text());messages=json.loads((root/'messages.json').read_text());assert trace['task']==task.name
        positions=[i for i,m in enumerate(messages) if m['role']=='assistant'];assert len(positions)==len(trace['trace'])
        samples=[]
        for at in positions:
            prompt=tokenizer.apply_chat_template(messages[:at],tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False)
            completion=tokenizer.encode(messages[at]['content'],add_special_tokens=False)+[tokenizer.eos_token_id]
            samples.append({'prompt':prompt,'completion':completion})
        core=SimpleNamespace(task=task,pipeline=trace['pipeline'],trace=trace['trace'],done=row['stop']=='completed',verified_submission=trace['fresh_replay_verified'],close=lambda:None)
        episodes.append(Episode(core,messages,samples,task_reward=row['task_reward'],reward=row['training_reward'],stop=row['stop']))
    return episodes,rows


def program_fingerprints(pipeline):
    """Measure textual/AST/table-alias variants without changing training SQL."""
    import json,hashlib,sqlglot
    from sqlglot.optimizer.qualify_tables import qualify_tables
    raw=[];syntax=[];aliases=[]
    for op in pipeline:
        if 'load' in op:raw.append(op);syntax.append(op);aliases.append(op);continue
        tree=sqlglot.parse_one(op['sql'],read='duckdb')
        raw.append(op);syntax.append({'sql':tree.sql(dialect='duckdb',normalize=True,comments=False)})
        normalized=qualify_tables(tree.copy(),dialect='duckdb',canonicalize_table_aliases=True)
        aliases.append({'sql':normalized.sql(dialect='duckdb',normalize=True,comments=False)})
    h=lambda rows:hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'raw':h(raw),'whitespace_normalized':h(syntax),'table_alias_normalized':h(aliases)}


def own_program_observation(task, pipeline):
    """Replay a model's own program and report its output, never an oracle output."""
    from .environment import ELTEnvironment
    from .warehouse import DuckDBWarehouse
    env=ELTEnvironment(task,DuckDBWarehouse)
    errors=[]
    try:
        for operation in pipeline:
            actions=([{'tool':'configure_load','args':{'source_id':operation['load'],'mode':'replace'}},
                      {'tool':'run_load','args':{'source_id':operation['load']}}] if 'load' in operation else
                     [{'tool':'sql','args':{'statement':operation['sql']}}])
            for action in actions:
                outcome=env.step(action).observation
                if 'error' in outcome:errors.append(outcome['error'])
        try:rows=env.warehouse.fetch(task.targets[0]).to_dict('records')
        except Exception:rows=[]
        return {'actual_model_output_rows':rows,'actual_tool_errors':errors}
    finally:env.close()


def public_repair_feedback(task, pipeline):
    """Select explanatory input rows plus the teacher's own observed output."""
    family=task.metadata['family']
    if family=='asof_boundary':
        example=task;first,second=list(example.sources.values())
        selected=next((r for r in first['rows'] if
            sum(p['product_id']==r['product_id'] and p['effective_day']<=r['ordered_day'] for p in second['rows'])>=2 and
            any(p['product_id']==r['product_id'] and p['effective_day']>r['ordered_day'] for p in second['rows'])),first['rows'][0])
        inputs={first['table']:[selected],second['table']:[r for r in second['rows'] if r['product_id']==selected['product_id']]}
        observation=own_program_observation(example,pipeline)
        outputs=[r for r in observation['actual_model_output_rows'] if r.get('order_id')==selected['order_id']]
        required=['order_id','total_price']
    else:
        example=admission_challenges(task)[-1];first,second=list(example.sources.values())
        inputs={first['table']:[r for r in first['rows'] if r['group_id']==1],second['table']:second['rows']}
        observation=own_program_observation(example,pipeline);outputs=observation['actual_model_output_rows'];required=['group_id','member_count','total_score']
    return {'scope':'exposed TRAIN failure only','public_requirement':task.instruction,
            'required_target_columns':required,'input_rows':inputs,
            'model_own_program':pipeline,'model_own_output_rows':outputs,
            'model_own_execution_errors':observation['actual_tool_errors'],
            'oracle_output_rows_provided':False,'reference_SQL_provided':False}


def public_contract_diagnostics(feedback):
    """Diagnose public output-schema/key coverage from inputs and own output only."""
    rows=feedback['model_own_output_rows']
    required=set(feedback['required_target_columns'])
    observed=set().union(*(set(row) for row in rows)) if rows else set()
    result={'missing_required_columns':sorted(required-observed),
            'unexpected_output_columns':sorted(observed-required)}
    key='group_id' if 'group_id' in required else 'order_id'
    inputs=[row for values in feedback['input_rows'].values() for row in values if key in row]
    input_keys={row[key] for row in inputs};output_keys={row[key] for row in rows if key in row}
    result['public_required_key']=key
    result['input_keys_missing_from_own_output']=sorted(input_keys-output_keys)
    result['rule']='The public task requires every input group, including groups with no remaining members.' if key=='group_id' else 'The public task requires one output for every input order, including orders with no effective price.'
    return result
