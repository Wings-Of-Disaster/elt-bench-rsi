"""Mechanically rebind verified model programs; every new TRAIN replay is graded."""
import json,copy,hashlib
from pathlib import Path
import sqlglot
from sqlglot import exp
from .local_train import LocalELTEnvironment,LOCAL_SYSTEM_PROMPT
from .warehouse import DuckDBWarehouse
from .teaching_trials import TeachingBundle,digest
from .curriculum_tasks import task_digest

def rebind_pipeline(source_task,pipeline,target_task):
    if source_task.metadata.get('split')!='train' or target_task.metadata.get('split')!='train':raise ValueError('TRAIN only')
    if source_task.metadata['family']!=target_task.metadata['family']:raise ValueError('Family mismatch')
    if len(source_task.sources)!=len(target_task.sources):raise ValueError('Source schema mismatch')
    names=dict(zip(source_task.targets,target_task.targets));ids={}
    for (old_id,old),(new_id,new) in zip(source_task.sources.items(),target_task.sources.items()):
        if old['columns']!=new['columns']:raise ValueError('Columns differ')
        names[old['table']]=new['table'];ids[old_id]=new_id
    output=[]
    for op in pipeline:
        if 'load' in op:output.append({'load':ids[op['load']]});continue
        tree=sqlglot.parse_one(op['sql'],read='duckdb')
        for node in tree.find_all(exp.Table):
            if node.name in names:node.set('this',exp.to_identifier(names[node.name]))
        for node in tree.find_all(exp.Column):
            if node.table in names:node.set('table',exp.to_identifier(names[node.table]))
        for node in tree.find_all(exp.TableAlias):
            if node.name in names:node.set('this',exp.to_identifier(names[node.name]))
        output.append({'sql':tree.sql(dialect='duckdb')})
    return output

def replay_memory_bundle(source_task,pipeline,tasks,tokenizer,role,source_identity,output,*,provide_table_catalog=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);samples=[];receipts=[]
    for i,task in enumerate(tasks):
        rebound=rebind_pipeline(source_task,pipeline,task);env=LocalELTEnvironment(task,DuckDBWarehouse,source_profiles=True,provide_table_catalog=provide_table_catalog);history=[{'role':'system','content':LOCAL_SYSTEM_PROMPT},{'role':'user','content':json.dumps(task.public())}];local=[]
        actions=[]
        for op in rebound:
            if 'load' in op:actions.extend([{'tool':'configure_load','args':{'source_id':op['load'],'mode':'replace'}},{'tool':'run_load','args':{'source_id':op['load']}}])
            else:actions.append({'tool':'sql','args':{'statement':op['sql']}})
        actions.append({'tool':'submit','args':{}})
        try:
            for action in actions:
                text=json.dumps(action,separators=(',',':'));prompt=tokenizer.apply_chat_template(history,tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False);completion=tokenizer.encode(text,add_special_tokens=False)+[tokenizer.eos_token_id];result=env.step(action);history.extend([{'role':'assistant','content':text},{'role':'user','content':json.dumps(result.observation,default=str)}]);local.append((tuple(prompt),tuple(completion)))
                if 'error' in result.observation:break
            folder=output/str(i);folder.mkdir(exist_ok=True);env.dump(folder/'execution_trace.json')
            receipts.append({'task':task.name,'task_sha256':task_digest(task),'verified':env.verified_submission,'pipeline_sha256':digest(rebound)})
            if env.verified_submission:samples.extend(local)
        finally:env.close()
    if len(receipts)!=len(tasks) or not all(r['verified'] for r in receipts):raise ValueError('A mechanically rebound TRAIN program failed; course rejected')
    (output/'replay_receipts.json').write_text(json.dumps({'method':'identifier rebinding only; original model SQL logic unchanged','source_identity':source_identity,'rows':receipts},indent=2)+'\n')
    return TeachingBundle(role+':verified_program_memory',role,'memory_'+source_task.metadata['family'],digest(receipts),source_identity,digest(pipeline),tuple(samples))
