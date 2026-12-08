"""TRAIN-only factorial tool-prompt/load-state transfer diagnostic."""
import argparse,json,time,contextlib
from pathlib import Path
from datetime import datetime,timezone
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,collect,close,LOCAL_SYSTEM_PROMPT
from elt_rlvr.environment import SYSTEM_PROMPT
from elt_rlvr.protocol_transfer_tasks import make_protocol_transfer_task
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=920001);p.add_argument('--index',type=int);p.add_argument('--condition',type=int,choices=range(4));p.add_argument('--per-family',type=int,default=1);p.add_argument('--paired-base',action='store_true');p.add_argument('--namespace-catalog',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default');identity=policy.parameter_digest();tasks=[make_protocol_transfer_task(f,a.seed+fi*a.per_family+i,semantic_names=a.namespace_catalog) for fi,f in enumerate(['asof_boundary','null_predicates']) for i in range(a.per_family)];rows=[]
conditions=([(True,True,False),(True,True,True)] if a.namespace_catalog else [(False,False,False),(True,False,False),(False,True,False),(True,True,False)]);conditions=conditions if a.condition is None else [conditions[a.condition]]
for prompt_aligned,state_aligned,catalog in conditions:
 for model_kind in (['candidate','base'] if a.paired_base else ['candidate']):
  label='prompt'+str(int(prompt_aligned))+'_state'+str(int(state_aligned))+('_catalog'+str(int(catalog)) if a.namespace_catalog else '')+'_'+model_kind
  with (policy.model.disable_adapter() if model_kind=='base' else contextlib.nullcontext()):
   eps,receipts=collect(policy,tasks,a.output/label,max_turns=12,max_tokens=768,context_tokens=8192,source_profiles=True,system_prompt=LOCAL_SYSTEM_PROMPT if prompt_aligned else SYSTEM_PROMPT,provide_load_state=state_aligned,provide_table_catalog=catalog)
  details=[]
  for ep,r in zip(eps,receipts):
   loaded=set();premature=0;qualified=0;errors=[]
   for step in ep.core.trace:
    action,obs=step['action'],step['observation']
    if action['tool']=='run_load' and 'error' not in obs:loaded.add(action['args']['source_id'])
    if action['tool']=='sql' and len(loaded)<len(ep.core.task.sources):premature+=1
    if obs.get('error')=='Only unqualified tables in the rollout namespace are accessible':qualified+=1
    if 'error' in obs:errors.append(obs['error'][:200])
   details.append({**r,'loaded_sources':len(loaded),'required_sources':len(ep.core.task.sources),'premature_sql_actions':premature,'qualified_name_rejections':qualified,'errors':errors})
  close(eps);rows.append({'label':label,'model_kind':model_kind,'aligned_prompt':prompt_aligned,'aligned_load_observation':state_aligned,'table_catalog':catalog,'cases':details,'successes':sum(r['fresh_replay_verified'] for r in details),'count':len(details)});report('condition_complete',**rows[-1])
assert policy.parameter_digest()==identity
result={'status':'protocol_alignment_train_pilot_complete','model':'Qwen3-8B','adapter_parameter_sha256':identity,'split':'train','official_data_used':False,'gold_rows_in_model_prompt':False,'optimizer_steps':0,'seed':a.seed,'semantic_table_names':a.namespace_catalog,'conditions':rows,'wall_seconds':time.monotonic()-t0};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');report('pilot_complete',conditions=[(r['label'],r['successes'],r['count']) for r in rows])
