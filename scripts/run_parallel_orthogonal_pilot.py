import argparse,os,sys,json,subprocess,time,socket
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--teacher',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
def stamp():return datetime.now(timezone.utc).isoformat()
def cpu_rows():
 rows=[]
 for c,_ in globals().get('children',[]):
  try:rows.append({'pid':c.pid,'stat':(Path('/proc')/str(c.pid)/'stat').read_text(),'io':(Path('/proc')/str(c.pid)/'io').read_text(),'wchan':(Path('/proc')/str(c.pid)/'wchan').read_text()})
  except OSError:pass
 return rows
def gpu():return {'at':stamp(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'worker_cpu':cpu_rows(), 'process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)}
devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');assert len(devices)>=8;(a.output/'remote_gpu_before.json').write_text(json.dumps(gpu(),indent=2)+'\n');children=[]
for i in range(8):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i];log=(a.output/f'gpu_{i}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_orthogonal_construction_pilot.py')),'--model',a.model,'--teacher',a.teacher if i==0 else a.model,'--output',str(a.output/f'worker_{i}'),'--index',str(i)];child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((child,log))
(a.output/'parallel_plan.json').write_text(json.dumps({'started_at':stamp(),'hostname':socket.gethostname(),'workers':8,'teacher':a.teacher,'learner':a.model,'roles':['A','B']*4,'goal':'actual orthogonal TRAIN course admission and 4 learner updates, then measured probe changes'},indent=2)+'\n')
launch_time=time.monotonic();smoke_stopped=False
while any(c.poll() is None for c,_ in children):
 if not smoke_stopped and time.monotonic()-launch_time>90 and children[0][0].poll() is None and not (a.output/'worker_0/teacher').exists():
  import signal
  os.kill(children[0][0].pid,signal.SIGUSR1);time.sleep(.2);children[0][0].terminate();smoke_stopped=True
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(gpu())+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();p=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(p.read_text()) if p.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','finished_at':stamp(),'workers':rows},indent=2)+'\n')
