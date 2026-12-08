"""Single-GPU stronger-teacher TRAIN admission and throughput smoke."""
import argparse,os,json,time,faulthandler,hashlib,shutil,tempfile,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
# One allocated GPU only; all other devices are free for existing work.
os.environ['CUDA_VISIBLE_DEVICES']=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
os.environ['HF_DEACTIVATE_ASYNC_LOAD']='1'
os.environ['HF_ENABLE_PARALLEL_LOADING']='true'
os.environ['HF_PARALLEL_LOADING_WORKERS']='4'
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);t0=time.monotonic();faulthandler.enable();faulthandler.dump_traceback_later(90,repeat=True)
def report(event,**kw):
 r={'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'event':event,**kw}
 with (a.output/'performance.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print(json.dumps(r),flush=True)
from elt_rlvr.local_train import LocalPolicy,collect,close
from elt_rlvr.recursive_experience import teacher_task,admission_challenges,program_fingerprints
from elt_rlvr.teaching_validation import validate_teaching_pipeline
from elt_rlvr.teaching_trials import bundle_from_episode,save_bundle
config=json.loads((Path(a.model)/'config.json').read_text());model_identity=hashlib.sha256((str(Path(a.model).resolve())+'\n'+json.dumps(config,sort_keys=True)).encode()).hexdigest()
report('strong_teacher_start',model=a.model,model_identity=model_identity,training_model_is_external_teacher=True)
# Read sequentially into local scratch before GPU transfer, avoiding remote mmap faults.
parent_pid=os.getpid()
health_code='''import os,sys,time,json,subprocess,pathlib
pid=int(sys.argv[1]);out=pathlib.Path(sys.argv[2])
while True:
 try:os.kill(pid,0)
 except ProcessLookupError:break
 r={'at':time.time(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)}
 with out.open('a') as f:f.write(json.dumps(r)+'\\n')
 time.sleep(5)
'''
health=subprocess.Popen([sys.executable,'-c',health_code,str(parent_pid),str(a.output/'remote_gpu_live.jsonl')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
local_model=Path(tempfile.mkdtemp(prefix='uiuc-strongteacher14b-'))
files=[f for f in Path(a.model).iterdir() if f.is_file()];needed=sum(f.stat().st_size for f in files)
if shutil.disk_usage(local_model).free<needed+1024**3:raise RuntimeError('Insufficient node scratch for measured sequential staging')
report('local_stage_start',bytes=needed,path=str(local_model))
for f in sorted(files):
 started=time.monotonic()
 with f.open('rb') as source,(local_model/f.name).open('wb') as target:shutil.copyfileobj(source,target,length=32*1024*1024)
 report('local_stage_file',file=f.name,bytes=f.stat().st_size,seconds=time.monotonic()-started)
report('local_stage_complete',path=str(local_model))
policy=LocalPolicy(str(local_model),memory_fraction=.8,seed=71,report=report);policy.enable_thinking=False
null=admission_challenges(teacher_task('null_predicates',980102))[-1];asof=teacher_task('asof_boundary',980101);tasks=[null,null,asof,asof]
with policy.model.disable_adapter():
 episodes,rows=collect(policy,tasks,a.output/'rollouts',sample=True,max_turns=12,max_tokens=768,context_tokens=16384,seed=1180001,source_profiles=True,provide_load_state=True,provide_table_catalog=True,allow_reasoning=False)
records=[]
for i,(episode,row,task) in enumerate(zip(episodes,rows,tasks)):
 challenges=admission_challenges(task,bank_seed=1200102 if task.metadata['family']=='null_predicates' else 1200101)
 contract=validate_teaching_pipeline(task,episode.core.pipeline,challenges) if episode.core.verified_submission else {'admitted':False,'passed':0,'challenge_count':3}
 r={'index':i,'family':task.metadata['family'],'source_reward':row['task_reward'],'source_verified':row['fresh_replay_verified'],'stop':row['stop'],'completion_tokens':sum(len(x['completion']) for x in episode.samples),'pipeline':episode.core.pipeline,'contract':contract,'fingerprints':program_fingerprints(episode.core.pipeline)};records.append(r)
 if contract['admitted']:save_bundle(bundle_from_episode(episode,'O',model_identity,exclude_failed_actions=True,tool_tokenizer=policy.tokenizer),a.output/f'admitted_{i}.json')
(a.output/'admission_attempts.json').write_text(json.dumps(records,indent=2)+'\n');close(episodes)
result={'status':'strong_teacher_admission_complete','model':a.model,'external_teacher':True,'candidates':len(rows),'admitted':sum(r['contract']['admitted'] for r in records),'optimizer_steps':0,'generated_completion_tokens':sum(r['completion_tokens'] for r in records),'elapsed_seconds':time.monotonic()-t0,'official_data_used':False,'final_audit_used':False,'model_identity':model_identity};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');report('strong_teacher_complete',**result);health.terminate();shutil.rmtree(local_model)
