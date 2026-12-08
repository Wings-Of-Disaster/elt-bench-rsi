"""Matched P0/P1 x feedback/no-feedback x family, same no-thinking token and turn budget."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
p=argparse.ArgumentParser();p.add_argument('--own-program',action='store_true');p.add_argument('--failure-task',action='store_true');p.add_argument('--workers',type=int,choices=[2,8],default=8);p.add_argument('--contract-diagnostics',action='store_true');p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--smoke-proof',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();proof=json.loads(a.smoke_proof.read_text());assert proof['complete'] and proof['valid_tool_JSON'];a.output.mkdir(parents=True,exist_ok=False)
def stamp():return datetime.now(timezone.utc).isoformat()
def gpu():return {'at':stamp(),'hostname':socket.gethostname(),'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)}
devices=(os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4,5,6,7').split(',');assert len(devices)>=a.workers;children=[];plan=[]
for i in range(a.workers):
 family='null_predicates' if a.workers==2 else ['asof_boundary','null_predicates'][i//4];teacher=('P0' if i==0 else 'P1') if a.workers==2 else ('P0' if (i//2)%2==0 else 'P1');feedback='counterexample' if a.workers==2 or i%2 else 'none';old_index=(0 if family=='asof_boundary' else 2)+(0 if teacher=='P0' else 1);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i];log=(a.output/f'gpu_{i}.log').open('ab');cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_generation2_repair.py')),'--model',a.model,'--adapter',a.adapter,'--output',str(a.output/f'worker_{i}'),'--teacher',teacher,'--family',family,'--feedback',feedback,'--previous',str(a.previous/f'worker_{old_index}')];cmd+=['--contract-diagnostics'] if a.contract_diagnostics else [];cmd+=['--failure-task'] if a.failure_task else [];cmd+=['--own-program'] if a.own_program else [];c=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((c,log));plan.append({'index':i,'teacher':teacher,'family':family,'feedback':feedback,'candidates':2,'max_turns':10,'max_tokens_per_turn':768,'thinking':False})
(a.output/'parallel_plan.json').write_text(json.dumps({'started_at':stamp(),'workers':a.workers,'public_contract_diagnostics':a.contract_diagnostics,'optimizer_steps':0,'plan':plan,'exposed_failure_inputs_are_train':True,'final_admission_bank_unexposed':True,'official_data_used':False},indent=2)+'\n')
while any(c.poll() is None for c,_ in children):
 with (a.output/'remote_gpu_live.jsonl').open('a') as f:f.write(json.dumps(gpu())+'\n')
 time.sleep(5)
rows=[]
for i,(c,l) in enumerate(children):
 l.close();f=a.output/f'worker_{i}/result.json';rows.append({'index':i,'exit_code':c.returncode,'result':json.loads(f.read_text()) if f.exists() else None})
(a.output/'parallel_summary.json').write_text(json.dumps({'status':'complete' if all(r['exit_code']==0 for r in rows) else 'partial_failure','finished_at':stamp(),'workers':rows},indent=2)+'\n')
