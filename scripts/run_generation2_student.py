"""Matched old/new teacher experience update from the same frozen P1."""
import argparse,json,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.recursive_experience import teacher_task
from elt_rlvr.protocol_transfer_tasks import make_protocol_transfer_task
from elt_rlvr.curriculum_tasks import make_curriculum_task,FAMILIES,task_digest
from elt_rlvr.procedural_memory import replay_memory_bundle
from elt_rlvr.teaching_trials import TrialBudget,train_slot,save_bundle,digest
p=argparse.ArgumentParser();p.add_argument('--rehearsal',action='store_true');p.add_argument('--course-seed',type=int,default=1300000);p.add_argument('--cached-before',type=Path);p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--teacher-run',type=Path,required=True);p.add_argument('--old-specs',type=Path,required=True);p.add_argument('--arm',choices=['old','new'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default');parent=policy.parameter_digest()
course=[make_protocol_transfer_task('asof_boundary',a.course_seed+i,semantic_names=i%2==0) for i in range(16)]
probe=[make_protocol_transfer_task('asof_boundary',1400000+i,semantic_names=i%2==0) for i in range(16)]+[make_curriculum_task(f,'train',1410000+i) for f in FAMILIES for i in range(2)]
if a.arm=='old':
 spec=next(r for r in json.loads(a.old_specs.read_text())['courses'] if r['role']=='B');source=make_curriculum_task(spec['family'],'train',spec['source_seed'],variant=spec['source_variant']);pipeline=spec['pipeline'];identity=json.loads(a.old_specs.read_text()).get('source_model_sha256','7b9847a1e1530259c3b60505e32f1c8aa99ca20bd26c8de4ac5ede00262cc347')
else:
 rows=json.loads((a.teacher_run/'admission_attempts.json').read_text());spec=next(r for r in rows if r['family']=='asof_boundary' and r['contract']['admitted']);source=teacher_task('asof_boundary',980101);pipeline=spec['pipeline'];identity=json.loads((a.teacher_run/'result.json').read_text())['model_identity']
bundle=replay_memory_bundle(source,pipeline,course,policy.tokenizer,'O',identity,a.output/'course_replays',provide_table_catalog=True);save_bundle(bundle,a.output/'course_bundle.json')
version_bundle=None
if a.rehearsal:
 version_spec=next(r for r in json.loads(a.old_specs.read_text())['courses'] if r['role']=='A');version_source=make_curriculum_task(version_spec['family'],'train',version_spec['source_seed'],variant=version_spec['source_variant']);version_course=[make_curriculum_task('version_status','train',a.course_seed+10000+i) for i in range(16)];version_bundle=replay_memory_bundle(version_source,version_spec['pipeline'],version_course,policy.tokenizer,'A','7b9847a1e1530259c3b60505e32f1c8aa99ca20bd26c8de4ac5ede00262cc347',a.output/'version_replays',provide_table_catalog=True);save_bundle(version_bundle,a.output/'version_bundle.json')
def evaluate(folder):
 rows=[]
 for at in range(0,len(probe),8):
  eps,r=collect(policy,probe[at:at+8],folder/str(at),max_turns=10,max_tokens=768,context_tokens=16384,source_profiles=True,provide_load_state=True,provide_table_catalog=True);rows.extend(r);close(eps)
 return rows
def score(rows):
 return {'overall':sum(r['fresh_replay_verified'] for r in rows),'count':len(rows),'families':{f:{'success':sum(r['fresh_replay_verified'] for r in rows if f in r['task']),'count':sum(f in r['task'] for r in rows)} for f in FAMILIES}}
if a.cached_before:
 cached=json.loads(a.cached_before.read_text());assert cached['parent_adapter_sha256']==parent and cached['probe_sha256']==digest([task_digest(t) for t in probe]);before=cached['rows_before'];(a.output/'cached_before_receipt.json').write_text(json.dumps({'source':str(a.cached_before),'source_sha256':hashlib.sha256(a.cached_before.read_bytes()).hexdigest(),'parent_adapter_sha256':parent,'probe_sha256':cached['probe_sha256'],'actual_new_before_rollouts':0},indent=2)+'\n')
else:before=evaluate(a.output/'before')
report('student_probe_before',score=score(before));optim=policy.torch.optim.AdamW(policy.params.values(),lr=1e-4,weight_decay=0);updates=[]
if a.rehearsal:
 for step in range(16):
  selected=version_bundle if step%2==0 else bundle
  rows=train_slot(policy,selected,optim,TrialBudget(tokens_per_slot=1024,updates_per_slot=1,learning_rate=1e-4));updates.extend(rows);report('balanced_rehearsal_step',step=step+1,course='version' if step%2==0 else 'asof')
else:updates=train_slot(policy,bundle,optim,TrialBudget(tokens_per_slot=16384,updates_per_slot=16,learning_rate=1e-4))
policy.model.save_pretrained(a.output/'adapter',safe_serialization=True);report('learner_updates_complete',optimizer_steps=len(updates),supervised_tokens=sum(x['assistant_tokens'] for x in updates));after=evaluate(a.output/'after');record={'status':'generation2_student_complete','arm':a.arm,'balanced_version_rehearsal':a.rehearsal,'course_seed':a.course_seed,'before_reused':bool(a.cached_before),'parent_adapter_sha256':parent,'candidate_adapter_sha256':policy.parameter_digest(),'course_instances_sha256':digest([task_digest(t) for t in course]),'probe_sha256':digest([task_digest(t) for t in probe]),'course_bundle_sha256':bundle.sha256,'teacher_pipeline_sha256':digest(pipeline),'optimizer_steps':len(updates),'supervised_tokens':sum(x['assistant_tokens'] for x in updates),'before':score(before),'after':score(after),'rows_before':before,'rows_after':after,'external_new_teacher':a.arm=='new','official_data_used':False,'final_audit_used':False,'all_tasks_are_train':True,'finished_at':datetime.now(timezone.utc).isoformat()};(a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n');report('student_complete',**{k:v for k,v in record.items() if not k.startswith('rows_')})
