"""Construct actual skill-specialized learner states from verified program memories."""
import argparse,json,time,faulthandler,signal
from pathlib import Path
from datetime import datetime,timezone
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.curriculum_tasks import make_curriculum_task,task_digest
from elt_rlvr.teaching_trials import load_bundle,TrialBudget,train_slot,digest
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--memory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);faulthandler.enable();faulthandler.register(signal.SIGUSR1,all_threads=True);faulthandler.dump_traceback_later(90,repeat=True)
t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
role='A' if a.index%2==0 else 'B';pair=a.index//2;settings=[(8192,8,3e-5),(16384,16,3e-5),(16384,16,1e-4),(32768,32,1e-4)];tokens,steps,lr=settings[pair];batch=[4,8,16,8][pair]
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);parent=policy.parameter_digest();bundle=load_bundle(a.memory/(role+'.json'));panel=[make_curriculum_task(f,'train',840000+i) for f in ['version_status','asof_boundary'] for i in range(8)]
def evaluate(folder,bs):
 rows=[];start=time.monotonic()
 for at in range(0,len(panel),bs):
  ep,r=collect(policy,panel[at:at+bs],folder/str(at),max_turns=10,max_tokens=512,context_tokens=8192,source_profiles=True);rows.extend(r);close(ep)
 report('evaluation_complete',folder=str(folder),batch_size=bs,episodes=len(rows),elapsed_seconds=time.monotonic()-start)
 return rows
def counts(rows):return {f:{'successes':sum(r['fresh_replay_verified'] for r in rows if f in r['task']),'count':sum(f in r['task'] for r in rows)} for f in ['version_status','asof_boundary']}
before=evaluate(a.output/'before',batch);(a.output/'initial_scores.json').write_text(json.dumps({'parent_adapter_sha256':parent,'batch_size':batch,'rows':before,'probe':counts(before)},indent=2)+'\n');policy.torch.save(policy.state(),a.output/'parent_state.pt');report('construction_start',role=role,tokens=tokens,steps=steps,lr=lr)
budget=TrialBudget(tokens_per_slot=tokens,updates_per_slot=steps,learning_rate=lr);optim=policy.torch.optim.AdamW(policy.params.values(),lr=lr,weight_decay=0);updates=train_slot(policy,bundle,optim,budget);policy.torch.save(policy.state(),a.output/'constructed_state.pt');report('construction_updates_complete',optimizer_steps=len(updates),supervised_tokens=sum(x['assistant_tokens'] for x in updates));after=evaluate(a.output/'after',8)
j={'status':'construction_evaluated','index':a.index,'pair':pair,'role':role,'family':'version_status' if role=='A' else 'asof_boundary','parent_adapter_sha256':parent,'constructed_adapter_sha256':policy.parameter_digest(),'panel_sha256':digest([task_digest(t) for t in panel]),'probe_before':counts(before),'probe_after':counts(after),'before_batch_size':batch,'after_batch_size':8,'optimizer_steps':len(updates),'supervised_tokens':sum(x['assistant_tokens'] for x in updates),'learning_rate':lr,'bundle_sha256':bundle.sha256,'finished_at':datetime.now(timezone.utc).isoformat(),'source':'verified model-generated logic with identifier-only TRAIN rebindings','official_data_read':False};(a.output/'result.json').write_text(json.dumps(j,indent=2)+'\n');report('state_finished',**j)
