import json,os,time
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.utils import logging
logging.disable_progress_bar()
from elt_rlvr.environment import SYSTEM_PROMPT
from elt_rlvr.task import load_fixture
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.28)
path='/root/models/Qwen3-4B-Instruct-2507'
start=time.monotonic()
t=AutoTokenizer.from_pretrained(path,local_files_only=True)
m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa')
messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':json.dumps(load_fixture('/root/Repo/elt_bench_rlvr/fixtures/orders.json').public())}]
ids=t.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt',return_dict=False).to(m.device)
with torch.no_grad():
 r=m.generate(ids,max_new_tokens=160,do_sample=False,pad_token_id=t.eos_token_id)
print(json.dumps({'seconds':time.monotonic()-start,'generated':t.decode(r[0,ids.shape[1]:],skip_special_tokens=True),'allocated_gb':torch.cuda.memory_allocated()/1024**3}),flush=True)
