"""Eight GPU slots execute matched P1/P2 teacher-quality TRAIN jobs."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--p1',required=True);p.add_argument('--p2-old',required=True);p.add_argument('--p2-new',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');assert len(devices)>=8
jobs=[{'teacher':teacher,'adapter':adapter,'family':family,'task_seed':1500000+100*seed_index+family_index,'bank_seed':1800000+100*seed_index+family_index} for seed_index in range(2) for family_index,family in enumerate(['asof_boundary','null_predicates']) for teacher,adapter in [('P1',a.p1),('P2old',a.p2_old),('P2new',a.p2_new)]]
(a.output/'parallel_plan.json').write_text(json.dumps({'workers':8,'jobs':jobs,'candidates_per_round':2,'rounds':2,'max_turns':10,'max_tokens_per_turn':768,'thinking':False,'TRAIN_only':True,'final_contract_feedback_provided':False,'official_data_used':False},indent=2)+'\n')
waiting=list(enumerate(jobs));active={};completed=[]
while waiting or active:
 for slot in range(8):
  if slot in active or not waiting:continue
  index,job=waiting.pop(0);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[slot];log=(a.output/f'gpu_{index}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_generation2_teacher.py')),'--model',a.model,'--adapter',job['adapter'],'--teacher',job['teacher'],'--family',job['family'],'--task-seed',str(job['task_seed']),'--candidates-per-round','2','--unexposed-contract-bank',str(job['bank_seed']),'--output',str(a.output/f'worker_{index}')];active[slot]=(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log,index)
 for slot,(process,log,index) in list(active.items()):
  code=process.poll()
  if code is not None:
   log.close();r=a.output/f'worker_{index}/result.json';completed.append({'index':index,'gpu_slot':slot,'exit_code':code,'result':json.loads(r.read_text()) if r.exists() else None});del active[slot]
 event={'at':datetime.now(timezone.utc).isoformat(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'active_jobs':{slot:index for slot,(_,_,index) in active.items()},'waiting_jobs':len(waiting)}
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
 time.sleep(5)
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in completed) else 'partial_failure','workers':sorted(completed,key=lambda r:r['index'])},indent=2)+'\n')
