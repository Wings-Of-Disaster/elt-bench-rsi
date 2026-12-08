#!/usr/bin/env python3
"""CPU algebra/contract checks for proposed state-conditioned paired teaching.
All score tables are synthetic, not model measurements.
"""
import argparse
import json
import math
from pathlib import Path

ARMS=('00','A0','0B','AB')

def interaction(scores):
    if set(scores)!=set(ARMS):raise ValueError('Four complete fixed-budget arms required')
    if any(not math.isfinite(v) for v in scores.values()):raise ValueError('Finite scores required')
    return scores['AB']-scores['A0']-scores['0B']+scores['00']

def validate_receipts(rows):
    if len(rows)!=4 or {r['arm'] for r in rows}!=set(ARMS):raise ValueError('Four unique arms required')
    for field in ('learner_parent_hash','optimizer_reset_hash','stage_probe_hash','inner_dev_hash','paired_seed','slots','tokens_per_slot','updates_per_slot'):
        if any(r[field]!=rows[0][field] for r in rows[1:]):raise ValueError('Unmatched '+field)
    if rows[0]['slots']!=2:raise ValueError('Exactly two training slots required')
    if any(r['stage_probe_split']!='training_probe' for r in rows):raise ValueError('Learner state must use training probes')
    if any(r['status']!='complete' for r in rows):raise ValueError('Incomplete actual trial')
    return interaction({r['arm']:r['score'] for r in rows})

def finite_menu_gradient(logits, rewards):
    """Exact softmax expected reward derivative for an enumerated four-arm menu."""
    mx=max(logits);ex=[math.exp(x-mx) for x in logits];p=[x/sum(ex) for x in ex]
    mean=sum(x*y for x,y in zip(p,rewards))
    return p,[x*(y-mean) for x,y in zip(p,rewards)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    synthetic={'00':.25,'A0':.375,'0B':.375,'AB':.75}
    inter=interaction(synthetic);assert inter==.25
    assert interaction({k:v+.125 for k,v in synthetic.items()})==inter
    logits=[0.,.2,-.2,.1];reward=[synthetic[k] for k in ARMS]
    prob,grad=finite_menu_gradient(logits,reward)
    _,shiftgrad=finite_menu_gradient(logits,[r-.25 for r in reward])
    assert max(abs(a-b) for a,b in zip(grad,shiftgrad))<1e-12
    assert abs(sum(grad))<1e-12
    # Finite-difference check, no ML package, model weights, or device access.
    def objective(x):
        pp,_=finite_menu_gradient(x,reward);return sum(a*b for a,b in zip(pp,reward))
    eps=1e-6
    for i in range(4):
        lo=logits.copy();hi=logits.copy();lo[i]-=eps;hi[i]+=eps
        assert abs((objective(hi)-objective(lo))/(2*eps)-grad[i])<1e-9
    rows=[dict(arm=arm,learner_parent_hash='SYNTHETIC_PARENT',optimizer_reset_hash='RESET',
          stage_probe_hash='TRAIN_PROBE',inner_dev_hash='INNER_DEV',paired_seed=1,
          slots=2,tokens_per_slot=4096,updates_per_slot=2,
          stage_probe_split='training_probe',status='complete',score=synthetic[arm]) for arm in ARMS]
    assert validate_receipts(rows)==.25
    rejects=[]
    for field,bad in [('learner_parent_hash','other'),('tokens_per_slot',8192),
                      ('stage_probe_hash','later_stage'),('paired_seed',2),
                      ('stage_probe_split','heldout_test'),('status','not_run')]:
        altered=[r.copy() for r in rows];altered[1][field]=bad
        try:validate_receipts(altered)
        except ValueError:rejects.append(field)
        else:raise AssertionError('Expected rejection '+field)
    out={'status':'CPU_CONTRACT_AND_ALGEBRA_ONLY_SYNTHETIC_SCORES','real_model_calls':0,'optimizer_steps':0,
         'synthetic_interaction':inter,'finite_menu_gradient_finite_difference':'passed',
         'rejected_mismatches':rejects,
         'notes':['Factorial interaction is descriptive under fixed slot budgets, not a model result.',
                  'Four forced arms need exact finite-menu expectation or supervised diagnostics, not fictitious on-policy samples.',
                  'Old stage credit may be used as a prior, never relabeled as current-stage measured reward.']}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'artifact':str(args.output),'status':out['status'],'mismatch_rejections':len(rejects)}))

if __name__=='__main__':main()
