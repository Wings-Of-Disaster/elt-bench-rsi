"""Eight-GPU TRAIN-only replication of a fixed prompt/load-state factorial."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--namespace-catalog',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
def stamp():return datetime.now(timezone.utc).isoformat()
def gpu():return {'at':stamp(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)}
devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');assert len(devices)>=8;children=[];plan=[]
for i in range(8):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i];log=(a.output/f'gpu_{i}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_protocol_alignment_pilot.py')),'--model',a.model,'--adapter',a.adapter,'--output',str(a.output/f'worker_{i}'),'--index',str(i),'--condition',str(i%2 if a.namespace_catalog else i%4),'--seed',str(970000+(i//2)*100 if a.namespace_catalog else 940000+(i//4)*100),'--per-family','2','--paired-base']+(['--namespace-catalog'] if a.namespace_catalog else []);c=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((c,log));plan.append({'index':i,'condition':i%2 if a.namespace_catalog else i%4,'seed_base':970000+(i//2)*100 if a.namespace_catalog else 940000+(i//4)*100,'cases_per_policy':4,'policies':['candidate','base']})
(a.output/'parallel_plan.json').write_text(json.dumps({'started_at':stamp(),'hostname':socket.gethostname(),'workers':8,'optimizer_steps':0,'task_split':'train','namespace_catalog':a.namespace_catalog,'official_data_used':False,'conditions':plan},indent=2)+'\n')
while any(c.poll() is None for c,_ in children):
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(gpu())+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();f=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(f.read_text()) if f.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','finished_at':stamp(),'workers':rows},indent=2)+'\n')
