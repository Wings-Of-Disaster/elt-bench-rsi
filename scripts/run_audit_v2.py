"""Independent audit of four frozen policies, no optimizer or model selection."""
import argparse,contextlib,json,time
from pathlib import Path
from datetime import datetime,timezone
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.audit_v2 import audit_v2_panel
from elt_rlvr.curriculum_tasks import task_digest,FAMILIES
from elt_rlvr.teaching_trials import digest
p=argparse.ArgumentParser();p.add_argument('--freeze-manifest',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--kind',choices=['P0','P1','P2old','P2new'],required=True);p.add_argument('--shard',type=int,choices=[0,1],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report)
if a.kind!='P0':set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default')
panel=audit_v2_panel();tasks=[t for i,t in enumerate(panel) if i%2==a.shard];identity=policy.parameter_digest();freeze=json.loads(a.freeze_manifest.read_text());assert digest([task_digest(t) for t in panel])==freeze['full_panel_sha256'];assert a.kind=='P0' or identity==freeze['models'][a.kind]['adapter_parameter_sha256'];rows=[]
manifest={'kind':a.kind,'shard':a.shard,'full_panel_sha256':digest([task_digest(t) for t in panel]),'shard_sha256':digest([task_digest(t) for t in tasks]),'adapter_sha256':identity if a.kind!='P0' else None,'base_adapter_disabled':a.kind=='P0','optimizer_steps':0,'split':'final_audit','audit_round':2,'checkpoint_selected_on_TRAIN_only':True,'source_profiles':True,'table_catalog':True,'load_state':True,'batch_size':8};(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with policy.model.disable_adapter() if a.kind=='P0' else contextlib.nullcontext():
 for at in range(0,len(tasks),8):
  episodes,r=collect(policy,tasks[at:at+8],a.output/'rollouts'/str(at),max_turns=10,max_tokens=768,context_tokens=16384,source_profiles=True,provide_load_state=True,provide_table_catalog=True);rows.extend(r);close(episodes)
assert policy.parameter_digest()==identity
results={**manifest,'status':'audit_v2_complete','successes':sum(r['fresh_replay_verified'] for r in rows),'count':len(rows),'by_family':{f:{'successes':sum(r['fresh_replay_verified'] for r in rows if f in r['task']),'count':sum(f in r['task'] for r in rows)} for f in FAMILIES},'rows':rows,'finished_at':datetime.now(timezone.utc).isoformat()};(a.output/'result.json').write_text(json.dumps(results,indent=2)+'\n');report('audit_v2_complete',successes=results['successes'],count=results['count'],kind=a.kind)
