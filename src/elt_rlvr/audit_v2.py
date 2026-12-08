"""Frozen second independent audit, created only after TRAIN selection."""
import copy,random
from dataclasses import asdict,replace
import yaml
from .curriculum_tasks import FAMILIES,make_curriculum_task
from .protocol_transfer_tasks import make_protocol_transfer_task,ProtocolTransferTask

def audit_v2_panel():
    tasks=[]
    for fi,family in enumerate(FAMILIES):
        for case in range(16):
            seed=2100000+fi*100+case
            task=make_curriculum_task(family,'final_audit',seed)
            if case%2:
                if family=='version_status':
                    d=asdict(task);d['sources']={'flat_files.'+v['table']:v for v in task.sources.values()};d['instruction']=yaml.safe_dump({'models':[{'name':task.targets[0],'description':task.instruction,'columns':[{'name':c} for c in ['entity_id','net_amount']]}]},sort_keys=False);task=ProtocolTransferTask(**d)
                else:task=make_protocol_transfer_task(family,seed,semantic_names=case%4==1,split='final_audit')
            if family=='null_predicates' and case%4==3:
                sources=copy.deepcopy(task.sources);members,blocked=list(sources.values());group=random.Random(seed).choice([1,2,3]);blocked['rows']=[{'blocked_user_id':r['user_id']} for r in members['rows'] if r['group_id']==group]+[{'blocked_user_id':None}];bans={r['blocked_user_id'] for r in blocked['rows'] if r['blocked_user_id'] is not None};expected=[]
                for g in sorted({r['group_id'] for r in members['rows']}):
                    eligible=[r for r in members['rows'] if r['group_id']==g and r['user_id'] not in bans];expected.append({'group_id':g,'member_count':len(eligible),'total_score':sum(r['score'] or 0 for r in eligible)})
                task=replace(task,sources=sources,gold={task.targets[0]:expected},metadata={**task.metadata,'boundary':'all_members_blocked'})
            task=replace(task,name='audit_v2_'+task.name,metadata={**task.metadata,'audit_round':2,'public_format':'described_namespace' if case%2 else 'original','official':False})
            tasks.append(task)
    return tasks
