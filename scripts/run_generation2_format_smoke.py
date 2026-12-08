"""One real P1 action with compact historical evidence and fresh episode state."""
import argparse,json,time,os
os.environ["CUDA_VISIBLE_DEVICES"]=(os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
from pathlib import Path
from types import SimpleNamespace
from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
from elt_rlvr.local_train import LocalPolicy,LOCAL_SYSTEM_PROMPT
from elt_rlvr.recursive_experience import teacher_task,public_repair_feedback
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
old=json.loads((a.previous/'admission_attempts.json').read_text());best=max(old,key=lambda r:r['source_reward']);task=teacher_task('asof_boundary',980101);full=public_repair_feedback(task,best['pipeline']);feedback={k:full[k] for k in ['input_rows','model_own_output_rows','model_own_execution_errors','required_target_columns']};feedback['episode_scope']='Historical failed episode, closed; no live state carries into this new episode.'
common='\nThe current episode starts with a fresh empty warehouse and no configured sources. Historical observations do not configure or load this episode. Focus only on the next tool action.';messages=[{'role':'system','content':LOCAL_SYSTEM_PROMPT+common+'\nRepair using observed TRAIN inputs and your own prior output, without reference SQL or oracle output. '+json.dumps(feedback,default=str)},{'role':'user','content':json.dumps(task.public())}]
policy=LocalPolicy(a.model,memory_fraction=.8,seed=71);set_peft_model_state_dict(policy.model,load_peft_weights(a.adapter,device='cpu'),adapter_name='default');policy.enable_thinking=False;t0=time.monotonic();prompt,tokens,text,complete=policy.generate([SimpleNamespace(messages=messages)],sample=False,max_tokens=768,context_tokens=8192)[0]
try:action=json.loads(text)
except ValueError:action=None
result={'complete':complete,'valid_tool_JSON':isinstance(action,dict) and set(action)=={'tool','args'},'thinking':False,'generated_tokens':len(tokens),'max_tokens':768,'elapsed_seconds':time.monotonic()-t0,'action':action,'optimizer_steps':0,'official_data_used':False};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');(a.output/'raw_generation.json').write_text(json.dumps({'text':text,'completion_tokens':tokens},indent=2)+'\n');print(json.dumps(result,indent=2))
