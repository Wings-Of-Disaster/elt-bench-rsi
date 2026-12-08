"""Matched no-thinking repair from public TRAIN counterexamples and own outputs."""
import argparse,contextlib,json,time
from pathlib import Path
from datetime import datetime,timezone
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.recursive_experience import teacher_task,admission_challenges,public_repair_feedback,program_fingerprints,public_contract_diagnostics
from elt_rlvr.teaching_validation import validate_teaching_pipeline
from elt_rlvr.teaching_trials import bundle_from_episode,save_bundle,digest
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--teacher',choices=['P0','P1'],required=True);p.add_argument('--family',choices=['asof_boundary','null_predicates'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--own-program',action='store_true');p.add_argument('--failure-task',action='store_true');p.add_argument('--contract-diagnostics',action='store_true');p.add_argument('--feedback',choices=['none','counterexample'],default='counterexample');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
seed=980101 if a.family=='asof_boundary' else 980102;task=teacher_task(a.family,seed);old=json.loads((a.previous/'admission_attempts.json').read_text());best=max(old,key=lambda r:r['source_reward']);feedback=public_repair_feedback(task,best['pipeline']);(a.output/'public_repair_feedback.json').write_text(json.dumps(feedback,indent=2)+'\n');model_feedback={k:feedback[k] for k in ['input_rows','model_own_output_rows','model_own_execution_errors','required_target_columns']};model_feedback['episode_scope']='Historical failed episode; it is closed and has no live configured or loaded sources in the current episode.';bank_seed=1100101 if a.family=='asof_boundary' else 1100102;challenges=admission_challenges(task,bank_seed=bank_seed)
if a.own_program: model_feedback['historical_model_generated_program']=feedback['model_own_program']
if a.contract_diagnostics: model_feedback['public_contract_violations']=public_contract_diagnostics(feedback)
if a.failure_task: task=admission_challenges(task)[-1]
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71,report=report);set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default');policy.enable_thinking=False;identity=policy.parameter_digest();report('repair_generation_start',teacher=a.teacher,family=a.family,candidates=2)
with (policy.model.disable_adapter() if a.teacher=='P0' else contextlib.nullcontext()):
 episodes,rows=collect(policy,[task]*2,a.output/'rollouts',sample=True,max_turns=10,max_tokens=768,context_tokens=16384,seed=seed+20000,source_profiles=True,provide_load_state=True,provide_table_catalog=True,allow_reasoning=False,system_suffix='\nThe current episode starts with a fresh empty warehouse and no configured sources. Historical observations do not configure or load this episode. Keep internal deliberation brief and focus only on the next tool action.'+(('\nRepair your program using these observed TRAIN input rows and your own prior output. Follow the public task requirement. No reference SQL or oracle output is provided. '+json.dumps(model_feedback,default=str)) if a.feedback=='counterexample' else ''))
records=[]
for i,(episode,row) in enumerate(zip(episodes,rows)):
 contract=validate_teaching_pipeline(task,episode.core.pipeline,challenges) if episode.core.verified_submission else {'admitted':False,'passed':0,'challenge_count':3,'challenges':[]}
 record={'teacher':a.teacher,'family':a.family,'candidate':i,'source_reward':row['task_reward'],'source_verified':row['fresh_replay_verified'],'stop':row['stop'],'completion_tokens':sum(len(x['completion']) for x in episode.samples),'admitted':contract['admitted'],'contract':contract,'fingerprints':program_fingerprints(episode.core.pipeline),'pipeline':episode.core.pipeline};records.append(record)
 if contract['admitted']:
  source_identity='7b9847a1e1530259c3b60505e32f1c8aa99ca20bd26c8de4ac5ede00262cc347' if a.teacher=='P0' else '7e0f341fb017bed56bd3ef106710d5728dc1b4c5730a18fb1c85911c423220e1';bundle=bundle_from_episode(episode,'O',source_identity,exclude_failed_actions=True,tool_tokenizer=policy.tokenizer);save_bundle(bundle,a.output/f'admitted_{i}.json')
(a.output/'admission_attempts.json').write_text(json.dumps(records,indent=2)+'\n');close(episodes);assert policy.parameter_digest()==identity
result={'status':'generation2_teacher_repair_complete','teacher':a.teacher,'family':a.family,'candidates':2,'admitted':sum(r['admitted'] for r in records),'generated_completion_tokens':sum(r['completion_tokens'] for r in records),'optimizer_steps':0,'official_data_used':False,'final_audit_used':False,'own_prior_program_provided':a.own_program,'exposed_failure_is_current_train_task':a.failure_task,'public_contract_diagnostics':a.contract_diagnostics,'thinking':False,'max_turns':10,'max_tokens_per_turn':768,'unexposed_final_admission_bank_seed':bank_seed,'public_failure_inputs_and_own_output_provided':a.feedback=='counterexample','feedback_condition':a.feedback,'oracle_output_provided':False,'finished_at':datetime.now(timezone.utc).isoformat()};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');report('teacher_repair_complete',**result)
