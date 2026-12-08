"""Real local model, official ELT task, original BIRD rows, cloud MotherDuck."""
from pathlib import Path
import os,json,time,hashlib,sqlite3,threading,argparse
from datetime import datetime,timezone
from dataclasses import replace
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from types import SimpleNamespace

p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--source-receipt',type=Path,required=True);p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--gold-root',type=Path,required=True);p.add_argument('--model-label');p.add_argument('--output',required=True);p.add_argument('--base-model',required=True);p.add_argument('--adapter');p.add_argument('--grounded',action='store_true');p.add_argument('--thinking',action='store_true');p.add_argument('--protocol-guard',action='store_true');p.add_argument('--max-turns',type=int,default=32);p.add_argument('--protocol-config');a=p.parse_args()
D=a.raw_root.resolve()
out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False);label=a.model_label or Path(a.base_model).name
receipt=json.loads(a.source_receipt.resolve().read_text());assert hashlib.sha256((D/'trains.sqlite').read_bytes()).hexdigest()==receipt['database_sha256']
for item in receipt['exports']:
 if hashlib.sha256((D/Path(item['path']).name).read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError('Source bytes changed')
with sqlite3.connect('file:'+str(D/'trains.sqlite')+'?mode=ro',uri=True) as d:
 d.row_factory=sqlite3.Row;cars=[dict(r) for r in d.execute('select * from cars order by id')]
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  parsed=urlsplit(self.path)
  if parsed.path=='/trains/cars':
   q=parse_qs(parsed.query);offset=int(q.get('offset',['0'])[0]);limit=int(q.get('limit',['1000'])[0]);body=json.dumps(cars[offset:offset+limit]).encode();ctype='application/json'
  elif parsed.path=='/train.csv':body=(D/'train.csv').read_bytes();ctype='text/csv'
  else:self.send_error(404);return
  self.send_response(200);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start();base='http://127.0.0.1:'+str(server.server_port)
os.environ['ELT_API_URL']=base
from elt_rlvr.task import load_official
from elt_rlvr.environment import ELTEnvironment
from elt_rlvr.motherduck_warehouse import MotherDuckWarehouse
from elt_rlvr.chat_rollout import run_episode,BackendError
from elt_rlvr.protocol_guard import run_guarded_episode
import elt_rlvr.chat_rollout as chat_runtime
if a.grounded:
 chat_runtime.SYSTEM_PROMPT+='\nBefore writing a transformation, use SQL to inspect representative rows and actual column types of every loaded source. Infer categorical encodings from observed source rows rather than guessing. If an execution error repeats, inspect the relevant source values and types and revise the failing expression. After creating the requested target, call submit.'
benchmark=str(a.benchmark_root.resolve())
gold=str(a.gold_root.resolve())
task=load_official(benchmark,'trains',gold,destination='motherduck')
sources={k:{**v,'options':dict(v['options'])} for k,v in task.sources.items()}
sources['flat_files.train']['options']['path']=base+'/train.csv'
task=replace(task,sources=sources,metadata={**task.metadata,'source_receipt':str(a.source_receipt.resolve()),'source_provisioning':'Faithful original BIRD SQLite exports served through task-owned HTTP API/CSV. Only source transport endpoints replaced.'})
protocol_config=json.loads(Path(a.protocol_config).read_text()) if a.protocol_config else None
if protocol_config and hashlib.sha256(protocol_config['system_prompt'].encode()).hexdigest()!=protocol_config['system_prompt_sha256']:raise RuntimeError('Frozen protocol prompt changed')
record={'started_at':datetime.now(timezone.utc).isoformat(),'status':'loading_model','task':'trains','official_task':True,'destination':'motherduck','model':label,'adapter':a.adapter,'grounded_prompt':a.grounded,'thinking':a.thinking,'protocol_guard':a.protocol_guard,'gpu_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'source_receipt':str(a.source_receipt.resolve()),'new_platform_jobs':0,'tinker_steps':0,'output':str(out)}
def emit(**kw):
 record.update(kw,updated_at=datetime.now(timezone.utc).isoformat());(out/'live_status.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
emit(protocol_configuration_sha256=hashlib.sha256(Path(a.protocol_config).read_bytes()).hexdigest() if a.protocol_config else None)
if a.prepare_only:
 preparation={'status':'prepared_no_model_or_cloud_calls','task':task.name,'source_receipt':str(a.source_receipt.resolve()),'source_row_counts':{item['source_sqlite_table']:item['rows'] for item in receipt['exports']},'targets':task.targets,'source_transport_only_replaced':True,'credential_reads':0,'model_calls':0,'cloud_calls':0};(out/'preparation_receipt.json').write_text(json.dumps(preparation,indent=2)+'\n');emit(status='prepared_no_model_or_cloud_calls');server.shutdown();print(json.dumps(preparation));raise SystemExit(0)
from elt_rlvr.local_train import LocalPolicy
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
import torch
policy=LocalPolicy(a.base_model,memory_fraction=.70,seed=127)
policy.enable_thinking=a.thinking
if a.adapter:
 weights=load_peft_weights(a.adapter,device='cpu');r=set_peft_model_state_dict(policy.model,weights,adapter_name='default')
 unexpected=list(r.unexpected_keys)
 if unexpected:raise RuntimeError('Unexpected adapter state keys')
 if protocol_config and protocol_config.get('checkpoint_adapter_sha256') and policy.parameter_digest()!=protocol_config['checkpoint_adapter_sha256']:raise RuntimeError('Checkpoint differs from frozen TRAIN selection')
 emit(adapter_loaded=True,adapter_parameter_sha256=policy.parameter_digest())
class Client:
 model=label+'/'+(Path(a.adapter).name if a.adapter else 'base')
 def complete(self,messages):
  (out/'live_messages.json').write_text(json.dumps(messages,indent=2)+'\n')
  start=time.monotonic();_,tokens,content,complete=policy.generate([SimpleNamespace(messages=messages)],sample=False,max_tokens=4096 if a.thinking else 2048,context_tokens=16384)[0]
  with (out/'raw_generations.jsonl').open('a') as f:f.write(json.dumps({'text':content,'tokens':len(tokens),'complete':complete})+'\n')
  if a.thinking and '</think>' in content:content=content.rsplit('</think>',1)[-1].strip()
  emit(status='model_rollout',model_calls=record.get('model_calls',0)+1,last_generated_tokens=len(tokens),last_generation_seconds=round(time.monotonic()-start,3))
  return content,('stop' if complete else 'length')
core=None
try:
 emit(status='opening_motherduck')
 core=ELTEnvironment(task,MotherDuckWarehouse,max_steps=a.max_turns,max_seconds=1800)
 emit(status='running_official_episode',cloud_namespace=core.warehouse.namespace)
 runner=run_guarded_episode if a.protocol_guard else run_episode
 kwargs={'max_turns':a.max_turns,'max_context_bytes':262144}
 if protocol_config:
  if not a.protocol_guard:raise RuntimeError('Frozen aligned protocol requires guarded runner')
  kwargs.update(system_prompt=protocol_config['system_prompt'],provide_load_state=protocol_config['provide_load_state'],provide_source_profiles=protocol_config['provide_source_profiles'],repair_object_closure=protocol_config['repair_object_closure'],max_duplicate_sql_rejections=protocol_config['max_duplicate_sql_rejections'],provide_table_catalog=protocol_config.get('provide_table_catalog',False))
 summary=runner(core,Client(),out,**kwargs)
 summary.update(protocol_configuration_sha256=record.get('protocol_configuration_sha256'),backend='local-huggingface',source_receipt=record['source_receipt'],source_row_counts={item['source_sqlite_table']:item['rows'] for item in receipt['exports']},source_transport='task-owned local API and CSV from official BIRD raw SQLite',adapter=a.adapter,official_task_definition_unchanged=True,grounded_prompt=a.grounded,thinking=a.thinking)
 (out/'rollout_summary.json').write_text(json.dumps(summary,indent=2)+'\n');emit(status='completed',summary=summary)
except Exception as exc:
 # Never echo native credential-bearing errors.
 emit(status='failed',error_type=type(exc).__name__)
 raise RuntimeError('Official rollout failed: '+type(exc).__name__) from None
finally:
 if core:
  core.close();emit(cloud_cleanup_completed=True)
 server.shutdown()
