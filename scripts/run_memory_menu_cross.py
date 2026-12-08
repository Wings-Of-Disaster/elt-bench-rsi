"""Equal-budget menu replay from two genuinely learned TRAIN skill states."""
import argparse,json,time,signal,faulthandler
from pathlib import Path
from datetime import datetime,timezone
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.curriculum_tasks import make_curriculum_task,task_digest
from elt_rlvr.teaching_trials import load_bundle,TrialBudget,train_slot,digest,execution_summary
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--memory',type=Path,required=True);p.add_argument('--parents',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--steps-per-slot',type=int,default=16);p.add_argument('--tokens-per-slot',type=int,default=16384);p.add_argument('--learning-rate',type=float,default=1e-4);p.add_argument('--state',choices=['A','B']);p.add_argument('--menu');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);faulthandler.enable();faulthandler.register(signal.SIGUSR1,all_threads=True)
t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
state=a.state or ('A' if a.index<4 else 'B');menu=a.menu or ['00','A0','0B','AB'][a.index%4];parent_dir=a.parents/('worker_6' if state=='A' else 'worker_7');parent_receipt=json.loads((parent_dir/'result.json').read_text());policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);policy.restore(policy.torch.load(parent_dir/'constructed_state.pt',map_location='cpu',weights_only=True));parent_hash=policy.parameter_digest();assert parent_hash==parent_receipt['constructed_adapter_sha256'];panel=[make_curriculum_task(f,'train',850000+i) for f in ['version_status','asof_boundary'] for i in range(8)]
def evaluate(folder):
 rows=[];start=time.monotonic()
 for at in range(0,len(panel),8):
  ep,r=collect(policy,panel[at:at+8],folder/str(at),max_turns=10,max_tokens=512,context_tokens=8192,source_profiles=True);rows.extend(r);close(ep)
 report('evaluation_complete',folder=str(folder),batch_size=8,episodes=len(rows),elapsed_seconds=time.monotonic()-start)
 return rows
def metrics(rows):
 return {f:execution_summary([r for r in rows if f in r['task']]) for f in ['version_status','asof_boundary']}|{'overall':execution_summary(rows)}
before=evaluate(a.output/'before');(a.output/'initial_scores.json').write_text(json.dumps({'state':state,'menu':menu,'parent_sha256':parent_hash,'rows':before},indent=2)+'\n');optim=policy.torch.optim.AdamW(policy.params.values(),lr=a.learning_rate,weight_decay=0);budget=TrialBudget(tokens_per_slot=a.tokens_per_slot,updates_per_slot=a.steps_per_slot,learning_rate=a.learning_rate);updates=[]
for slot,role in enumerate(menu):
 role={'0':'O'}.get(role,role);bundle=load_bundle(a.memory/(role+'.json'));u=train_slot(policy,bundle,optim,budget);updates.extend(u);report('menu_slot_complete',slot=slot,role=role,optimizer_steps=len(updates),supervised_tokens=sum(x['assistant_tokens'] for x in updates))
policy.torch.save(policy.state(),a.output/'child_state.pt');after=evaluate(a.output/'after');result={'status':'menu_evaluated','state':state,'menu':menu,'parent_sha256':parent_hash,'child_sha256':policy.parameter_digest(),'panel_sha256':digest([task_digest(t) for t in panel]),'before':metrics(before),'after':metrics(after),'exact_gain':execution_summary(after)['success_rate']-execution_summary(before)['success_rate'],'mean_execution_reward_gain':execution_summary(after)['mean_task_reward']-execution_summary(before)['mean_task_reward'],'optimizer_steps':len(updates),'assistant_tokens':sum(x['assistant_tokens'] for x in updates),'learning_rate':a.learning_rate,'official_data_read':False,'measurement_split':'TRAIN','finished_at':datetime.now(timezone.utc).isoformat()};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');report('menu_finished',**result)
