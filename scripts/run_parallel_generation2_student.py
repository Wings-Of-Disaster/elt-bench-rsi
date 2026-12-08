"""Two-arm fixed-budget TRAIN pilot from a shared P1 adapter."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--rehearsal',action='store_true');p.add_argument('--pairs',type=int,choices=[1,4],default=1);p.add_argument('--cached-before');p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--teacher-run',required=True);p.add_argument('--old-specs',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');children=[]
for i,arm in enumerate(['old','new']*a.pairs):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i];log=(a.output/f'gpu_{i}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_generation2_student.py')),'--model',a.model,'--adapter',a.adapter,'--teacher-run',a.teacher_run,'--old-specs',a.old_specs,'--output',str(a.output/f'worker_{i}'),'--arm',arm];cmd+=['--course-seed',str(1300000+100*(i//2))];cmd+=['--cached-before',a.cached_before] if a.cached_before else [];cmd+=['--rehearsal'] if a.rehearsal else [];children.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
(a.output/'parallel_plan.json').write_text(json.dumps({'workers':2*a.pairs,'arms':['old','new']*a.pairs,'variation_unit':'four independent TRAIN course instance sets' if a.pairs==4 else 'one TRAIN pilot pair','steps_per_arm':16,'tokens_per_arm':16384,'shared_initialization':'frozen P1','TRAIN_only':True,'balanced_version_rehearsal':a.rehearsal,'evaluation_batch_size':8},indent=2)+'\n')
while any(c.poll() is None for c,_ in children):
 r={'at':datetime.now(timezone.utc).isoformat(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)}
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();p=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(p.read_text()) if p.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','workers':rows},indent=2)+'\n')
