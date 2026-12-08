"""TRAIN-only, model-generated orthogonal courses and genuine learner updates."""
import argparse,copy,json,hashlib,gc,time,faulthandler,signal
from pathlib import Path
from dataclasses import replace
from datetime import datetime,timezone
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.curriculum_tasks import make_curriculum_task,task_digest
from elt_rlvr.teaching_trials import bundle_from_episode,save_bundle,TrialBudget,train_slot,digest
from elt_rlvr.teaching_validation import validate_teaching_pipeline
p=argparse.ArgumentParser();p.add_argument('--teacher',required=True);p.add_argument('--model',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
faulthandler.enable();faulthandler.register(signal.SIGUSR1,all_threads=True);faulthandler.dump_traceback_later(45,repeat=True)
wall_start=time.monotonic()
def report(event,**kwargs):
 row={'at':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-wall_start,'event':event,**kwargs}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(json.dumps(row),flush=True)
role='A' if a.index%2==0 else 'B';family='join_multiplicity' if role=='A' else 'asof_boundary';seed=2026120800+a.index
source=make_curriculum_task(family,'train',seed);source=replace(source,metadata={**source.metadata,'generation_variant':'mixed','variant':role,'teaching_role':role})
manifest={'started_at':datetime.now(timezone.utc).isoformat(),'role':role,'family':family,'seed':seed,'teacher':a.teacher,'learner':a.model,'split':'train','official_data_read':False,'optimizer_steps':0}
(a.output/'live_status.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'event':'loading_teacher',**manifest}),flush=True)
teacher=LocalPolicy(a.teacher,memory_fraction=.85,seed=71,report=report)
report('teacher_ready')
challenges=[]
for k in [2026121001,2026121002]:
 generated=make_curriculum_task(family,'train',k);sources=copy.deepcopy(source.sources)
 for old,new in zip(sources.values(),generated.sources.values()):
  assert old['columns']==new['columns'];old['rows']=copy.deepcopy(new['rows'])
 challenges.append(replace(source,name=source.name+'_check_'+str(k),sources=sources,gold={source.targets[0]:next(iter(generated.gold.values()))},metadata={**source.metadata,'challenge_seed':k,'challenge_mode':'independent_train_instance'}))
feedback='';admitted=False;best_reward=0;attempt_records=[]
for attempt in range(3):
 report('teacher_revision_start',attempt=attempt+1,batch_size=4)
 episodes,rows=collect(teacher,[source]*4,a.output/f'teacher_attempt_{attempt+1}',sample=True,max_turns=12,max_tokens=1024,context_tokens=8192,seed=seed+attempt*1000,source_profiles=True,system_suffix=feedback)
 for i,(candidate,row) in enumerate(zip(episodes,rows)):
  report_row=validate_teaching_pipeline(source,candidate.core.pipeline,challenges) if candidate.core.verified_submission else {'admitted':False,'passed':0,'challenge_count':2,'reason':'teacher_original_task_failed'}
  attempt_records.append({'attempt':attempt+1,'candidate':i,'reward':row['task_reward'],'contract':report_row})
  if report_row['admitted'] and not admitted:
   admitted=True;e=candidate;report_case=report_row
 (a.output/'teaching_search.json').write_text(json.dumps(attempt_records,indent=2)+'\n')
 report('teacher_revision_complete',attempt=attempt+1,admitted=admitted,best_actual_reward=max(x['task_reward'] for x in rows))
 if admitted:
  close([c for c in episodes if c is not e]);episodes=[e];break
 index=max(range(len(rows)),key=lambda i:rows[i]['task_reward']);best_reward=max(best_reward,rows[index]['task_reward']);failed=episodes[index]
 try:observed=failed.core.warehouse.fetch(source.targets[0]).to_dict('records')
 except Exception:observed=[]
 feedback='\nPrevious candidates failed on this TRAIN task. Revise using this measured execution feedback, not a reference SQL. '+json.dumps({'source_split':'train','previous_reward':rows[index]['task_reward'],'required_columns':list(source.gold[source.targets[0]][0]),'source_rows':{k:v['rows'] for k,v in source.sources.items()},'expected_target_rows':source.gold[source.targets[0]],'observed_target_rows':observed},default=str)
 close(episodes)
if not admitted:
 manifest.update(status='teacher_not_admitted',teacher_reward=best_reward,teacher_candidates=len(attempt_records),finished_at=datetime.now(timezone.utc).isoformat());(a.output/'result.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True);raise SystemExit(0)
(a.output/'teaching_admission.json').write_text(json.dumps(report_case,indent=2)+'\n')
student=teacher if a.teacher==a.model else LocalPolicy(a.model,memory_fraction=.85,seed=71,report=report)
report('student_ready',reused_teacher=a.teacher==a.model)
identity=digest({'teacher_model':a.teacher,'config_sha256':hashlib.sha256((Path(a.teacher)/'config.json').read_bytes()).hexdigest(),'weight_file_sizes':[(f.name,f.stat().st_size) for f in sorted(Path(a.teacher).glob('*.safetensors'))]})
bundle=bundle_from_episode(e,role,identity,exclude_failed_actions=True,tool_tokenizer=student.tokenizer);save_bundle(bundle,a.output/'teaching_bundle.json');close(episodes);del teacher;gc.collect();student.torch.cuda.empty_cache();report('training_probe_before_start')
parent=student.parameter_digest();student.torch.save(student.state(),a.output/'parent_state.pt')
panel=[make_curriculum_task(f,'train',s) for f in ['join_multiplicity','asof_boundary'] for s in [2026121101,2026121102]]
before,b=collect(student,panel,a.output/'before',max_turns=12,max_tokens=512,context_tokens=8192,source_profiles=True);close(before)
budget=TrialBudget(tokens_per_slot=2048,updates_per_slot=4,learning_rate=3e-5);optim=student.torch.optim.AdamW(student.params.values(),lr=budget.learning_rate,weight_decay=0);updates=train_slot(student,bundle,optim,budget);student.torch.save(student.state(),a.output/'constructed_state.pt')
report('learner_updates_complete',optimizer_steps=len(updates));after,z=collect(student,panel,a.output/'after',max_turns=12,max_tokens=512,context_tokens=8192,source_profiles=True);close(after)
def scores(rs):
 return {f:{'successes':sum(r['fresh_replay_verified'] for r in rs if f in r['task']),'count':sum(f in r['task'] for r in rs)} for f in ['join_multiplicity','asof_boundary']}
manifest.update(status='construction_evaluated',optimizer_steps=len(updates),supervised_tokens=sum(x['assistant_tokens'] for x in updates),parent_adapter_sha256=parent,constructed_adapter_sha256=student.parameter_digest(),probe_before=scores(b),probe_after=scores(z),probe_panel_sha256=digest([task_digest(t) for t in panel]),finished_at=datetime.now(timezone.utc).isoformat(),teacher_checkpoint_identity_method='config hash and weight file sizes; no full weight digest claim');(a.output/'result.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
