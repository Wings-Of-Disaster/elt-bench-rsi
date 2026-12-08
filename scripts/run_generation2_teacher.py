"""P0/P1 produce new raw programs under equal bounded TRAIN generation budgets."""
import argparse,contextlib,json,time
from pathlib import Path
from datetime import datetime,timezone
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.recursive_experience import teacher_task,admission_challenges,recover_generated_episodes,program_fingerprints,public_repair_feedback,public_contract_diagnostics
from elt_rlvr.teaching_validation import validate_teaching_pipeline
from elt_rlvr.teaching_trials import bundle_from_episode,save_bundle,digest
p=argparse.ArgumentParser();p.add_argument('--task-seed',type=int);p.add_argument('--candidates-per-round',type=int,default=4);p.add_argument('--unexposed-contract-bank',type=int);p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--teacher',choices=['P0','P1','P2old','P2new'],required=True);p.add_argument('--family',choices=['asof_boundary','null_predicates'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-from',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default');adapter_identity=policy.parameter_digest();seed=a.task_seed if a.task_seed is not None else (980101 if a.family=='asof_boundary' else 980102);task=teacher_task(a.family,seed);challenges=admission_challenges(task,bank_seed=a.unexposed_contract_bank);feedback='';records=[];admitted=0;generated_tokens=0;unique=set();first_bundle=False
for round_index in range(2):
 recovered=round_index==0 and a.resume_from is not None
 if recovered:
  episodes,rows=recover_generated_episodes(a.resume_from/'round_0',task,policy.tokenizer)
  old_events=[json.loads(l) for l in (a.resume_from/'performance.jsonl').read_text().splitlines()]
  generated_tokens+=sum(e['generated_tokens'] for e in old_events if e.get('event')=='generation_complete')
  report('recovered_original_round',path=str(a.resume_from/'round_0'),original_generated_tokens=generated_tokens,action_text_edited=False,token_ids_reencoded_from_original_text=True)
 else:
  with (policy.model.disable_adapter() if a.teacher=='P0' else contextlib.nullcontext()):
   episodes,rows=collect(policy,[task]*a.candidates_per_round,a.output/f'round_{round_index}',sample=True,max_turns=10,max_tokens=768,context_tokens=16384 if a.unexposed_contract_bank else 8192,seed=seed+round_index*1000,source_profiles=True,provide_load_state=True,provide_table_catalog=True,system_suffix=feedback)
 summaries=[]
 for i,(episode,row) in enumerate(zip(episodes,rows)):
  tokens=sum(len(s['completion']) for s in episode.samples)
  if not recovered:generated_tokens+=tokens
  contract=validate_teaching_pipeline(task,episode.core.pipeline,challenges) if episode.core.verified_submission else {'admitted':False,'passed':0,'challenge_count':3,'challenges':[]}
  record={'round':round_index,'candidate':i,'source_reward':row['task_reward'],'source_verified':row['fresh_replay_verified'],'completion_tokens':None if recovered else tokens,'retokenized_completion_tokens':tokens if recovered else None,'fingerprints':program_fingerprints(episode.core.pipeline),'admitted':contract['admitted'],'contract':contract,'pipeline_sha256':digest(episode.core.pipeline),'pipeline':episode.core.pipeline,'teacher':a.teacher};records.append(record);(a.output/'admission_attempts.json').write_text(json.dumps(records,indent=2)+'\n')
  if contract['admitted']:
   admitted+=1;unique.add(record['pipeline_sha256']);identity=digest({'base_model_sha256':'7b9847a1e1530259c3b60505e32f1c8aa99ca20bd26c8de4ac5ede00262cc347','adapter_sha256':adapter_identity,'adapter_disabled':a.teacher=='P0'});bundle=bundle_from_episode(episode,'O',identity,exclude_failed_actions=True,tool_tokenizer=policy.tokenizer);save_bundle(bundle,a.output/f'admitted_round{round_index}_{i}.json')
   if not first_bundle:save_bundle(bundle,a.output/'first_admitted_bundle.json');first_bundle=True
  if a.unexposed_contract_bank:
   visible=public_repair_feedback(task,episode.core.pipeline)
   summaries.append({'source_reward':row['task_reward'],'own_generated_pipeline':episode.core.pipeline,'public_contract_violations':public_contract_diagnostics(visible),'exposed_TRAIN_inputs':visible['input_rows'],'own_output_on_exposed_TRAIN_inputs':visible['model_own_output_rows'],'tool_errors':visible['model_own_execution_errors']})
  else:
   summaries.append({'source_reward':row['task_reward'],'passed_independent_contracts':contract['passed'],'failed_modes':[c['challenge_mode'] for c in contract['challenges'] if not c['fresh_replay_verified']],'tool_errors':[step['observation']['error'] for step in episode.core.trace if 'error' in step['observation']][-2:],'own_generated_pipeline':episode.core.pipeline})
 close(episodes);feedback='\nThe current episode starts with an empty warehouse and no configured or loaded sources. All following evidence describes a closed historical episode. These are measured outcomes from your prior TRAIN attempts. Revise your own program using execution evidence. No reference SQL or expected target rows are provided. '+json.dumps(summaries,default=str)[:10000];(a.output/'admission_attempts.json').write_text(json.dumps(records,indent=2)+'\n');report('teacher_round_complete',teacher=a.teacher,family=a.family,round=round_index,admitted=admitted,generated_completion_tokens=generated_tokens)
r={'status':'generation2_teacher_complete','adapter_sha256':adapter_identity,'unexposed_final_admission_bank':a.unexposed_contract_bank,'hidden_contract_feedback_provided':False if a.unexposed_contract_bank else None,'teacher':a.teacher,'family':a.family,'candidates':len(records),'admitted':admitted,'unique_admitted_programs':len(unique),'unique_whitespace_normalized_programs':len({r['fingerprints']['whitespace_normalized'] for r in records if r['admitted']}),'unique_table_alias_normalized_programs':len({r['fingerprints']['table_alias_normalized'] for r in records if r['admitted']}),'structural_counts_are_algorithm_novelty_measure':False,'resumed_round0':a.resume_from is not None,'generated_completion_tokens':generated_tokens,'admissions_per_1000_completion_tokens':admitted*1000/max(1,generated_tokens),'fixed_generation_budget':{'rounds':2,'candidates_per_round':a.candidates_per_round,'max_turns':10,'max_completion_tokens_per_turn':768},'optimizer_steps':0,'official_data_used':False,'split':'train','source_task':task.name,'first_admitted_bundle':str(a.output/'first_admitted_bundle.json') if first_bundle else None,'finished_at':datetime.now(timezone.utc).isoformat()};(a.output/'result.json').write_text(json.dumps(r,indent=2)+'\n');report('teacher_finished',**r)
