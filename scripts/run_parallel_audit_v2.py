import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--freeze-manifest',required=True);p.add_argument('--model',required=True);p.add_argument('--p1',required=True);p.add_argument('--p2-old',required=True);p.add_argument('--p2-new',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');children=[]
for index in range(8):
 kind=['P0','P1','P2old','P2new'][index%4];adapter={'P0':a.p1,'P1':a.p1,'P2old':a.p2_old,'P2new':a.p2_new}[kind];env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[index];log=(a.output/f'gpu_{index}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_audit_v2.py')),'--freeze-manifest',a.freeze_manifest,'--model',a.model,'--adapter',adapter,'--kind',kind,'--shard',str(index//4),'--output',str(a.output/f'worker_{index}')];children.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
(a.output/'parallel_plan.json').write_text(json.dumps({'workers':8,'models':['P0','P1','P2old','P2new'],'shards':2,'episodes_per_model':64,'optimizer_steps':0,'checkpoint_selection_frozen_before_audit':True,'audit_data_used_for_training':False},indent=2)+'\n')
while any(c.poll() is None for c,_ in children):
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps({'at':datetime.now(timezone.utc).isoformat(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)})+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();p=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(p.read_text()) if p.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','workers':rows},indent=2)+'\n')
