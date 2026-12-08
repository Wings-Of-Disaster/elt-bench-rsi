"""Small matched P0/P1 admission pilot, four existing GPUs, no model updates."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-from',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
def stamp():return datetime.now(timezone.utc).isoformat()
def gpu():return {'at':stamp(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)}
devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');assert len(devices)>=4;children=[];plan=[]
for i in range(4):
 teacher='P0' if i%2==0 else 'P1';family=['asof_boundary','null_predicates'][i//2];env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i];log=(a.output/f'gpu_{i}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_generation2_teacher.py')),'--model',a.model,'--adapter',a.adapter,'--output',str(a.output/f'worker_{i}'),'--teacher',teacher,'--family',family]+(['--resume-from',str(a.resume_from/f'worker_{i}')] if a.resume_from else []);c=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((c,log));plan.append({'index':i,'teacher':teacher,'family':family})
(a.output/'parallel_plan.json').write_text(json.dumps({'started_at':stamp(),'workers':4,'optimizer_steps':0,'generation_budget_per_worker':{'rounds':2,'candidates_per_round':4,'max_turns':10,'max_tokens_per_turn':768},'plan':plan,'official_data_used':False},indent=2)+'\n')
while any(c.poll() is None for c,_ in children):
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(gpu())+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();f=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(f.read_text()) if f.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','finished_at':stamp(),'workers':rows},indent=2)+'\n')
