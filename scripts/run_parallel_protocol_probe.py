"""Eight assigned GPUs, new TRAIN instances, four protocol ablations, no updates."""
import argparse,json,os,socket,subprocess,sys,time,threading
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter');p.add_argument('--output',type=Path,required=True);p.add_argument('--multifamily',action='store_true');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
def now():return datetime.now(timezone.utc).isoformat()
def stats():
 return {'at':now(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)}
(a.output/'remote_gpu_before.json').write_text(json.dumps(stats(),indent=2)+'\n')
devices=[x for x in (os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',') if x];assert len(devices)>=8
children=[];start=time.monotonic()
for i in range(8):
 seed=2026120711+i;folder=a.output/f'worker_{i}';env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i]
 cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_protocol_recovery_probe.py')),'--model',a.model,'--output',str(folder),'--seeds',str(seed),'--conditions','strict','profile_only','format_only','guarded']
 if a.adapter:cmd.extend(['--adapter',a.adapter])
 if a.multifamily:
  family=['version_status','join_multiplicity','asof_boundary','null_predicates'][i%4]
  at=cmd.index('--conditions');cmd[at:at+5]=['--conditions','base_strict','strict','base_profile_only','profile_only'];cmd.extend(['--family',family])
 log=(a.output/f'gpu_{i}.log').open('ab');child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((child,log,seed))
(a.output/'parallel_plan.json').write_text(json.dumps({'started_at':now(),'hostname':socket.gethostname(),'workers':8,'seeds':[c[2] for c in children],'pids':[c[0].pid for c in children],'conditions':['base_strict','strict','base_profile_only','profile_only'] if a.multifamily else ['strict','profile_only','format_only','guarded'],'split':'train','model_variant':'trained_adapter' if a.adapter else 'frozen_base','adapter':a.adapter,'optimizer_steps':0,'official_data_read':False},indent=2)+'\n')
while any(c.poll() is None for c,_,_ in children):
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(stats())+'\n')
 time.sleep(5)
results=[]
for i,(c,log,seed) in enumerate(children):
 log.close();f=a.output/f'worker_{i}/summary.json';rows=json.loads(f.read_text()) if f.exists() else [];results.append({'seed':seed,'exit_code':c.returncode,'results':rows})
record={'finished_at':now(),'elapsed_seconds':time.monotonic()-start,'status':'complete' if all(r['exit_code']==0 for r in results) else 'partial_failure','workers':results,'optimizer_steps':0,'official_data_read':False};(a.output/'parallel_summary.json').write_text(json.dumps(record,indent=2)+'\n');(a.output/'remote_gpu_after.json').write_text(json.dumps(stats(),indent=2)+'\n');print(json.dumps(record),flush=True)
if record['status']!='complete':raise SystemExit(1)
