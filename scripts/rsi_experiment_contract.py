#!/usr/bin/env python3
"""CPU-only RSI experimental contract and preflight. Does not train or launch jobs.

Self-tests use synthetic receipts exclusively. A validated receipt is a structurally
consistent claim; model/optimizer/evaluation artifacts must still be audited.
"""
from __future__ import annotations
import argparse
import copy
import dataclasses
import json
import math
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Budget:
    optimizer_steps: int = 4
    generated_training_tokens: int = 8192
    rollout_tool_limit: int = 24


@dataclasses.dataclass(frozen=True)
class ResearchState:
    state_id: str
    phase: str
    solver_parent_hash: str
    researcher_parent_hash: str
    optimizer_initial_state_hash: str
    memory_snapshot_hash: str
    inner_dev_hash: str
    paired_seed: int
    budget: Budget = dataclasses.field(default_factory=Budget)


def standardized_advantages(rewards):
    if not rewards or any(not math.isfinite(x) for x in rewards):
        raise ValueError('Nonempty finite rewards required')
    m = sum(rewards) / len(rewards)
    s = (sum((x-m)**2 for x in rewards) / len(rewards))**.5
    return [0.0]*len(rewards) if s < 1e-8 else [(x-m)/s for x in rewards]


def validate_split_ids(splits):
    """Instance IDs are necessary; semantic/family splits require separate audit."""
    seen = {}
    for name, identifiers in splits.items():
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f'Duplicate IDs inside {name}')
        for key in identifiers:
            if key in seen:
                raise ValueError(f'Instance {key} overlaps {seen[key]} and {name}')
            seen[key] = name


def validate_receipt(state, receipt):
    expected = {
        'state_id': state.state_id,
        'solver_parent_hash': state.solver_parent_hash,
        'optimizer_initial_state_hash': state.optimizer_initial_state_hash,
        'memory_snapshot_hash': state.memory_snapshot_hash,
        'inner_dev_hash': state.inner_dev_hash,
        'seed': state.paired_seed,
        'optimizer_steps': state.budget.optimizer_steps,
        'generated_training_tokens': state.budget.generated_training_tokens,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f'Matched-trial violation: {key}')
    if receipt.get('status') != 'complete':
        raise ValueError('Incomplete infrastructure/optimization receipt')
    if receipt.get('child_checkpoint_hash') in (None, '', state.solver_parent_hash):
        raise ValueError('No distinct child checkpoint recorded')
    for key in ['before_scores', 'after_scores']:
        scores = receipt.get(key)
        if not isinstance(scores, list) or not scores:
            raise ValueError('No per-instance execution scores')
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
            raise ValueError('Invalid execution score')
    if len(receipt['before_scores']) != len(receipt['after_scores']):
        raise ValueError('Before/after evaluation panels differ')
    for key in ['training_receipt_path', 'eval_receipt_path', 'action_path']:
        if not receipt.get(key):
            raise ValueError(f'Missing audit pointer: {key}')
    return sum(receipt['after_scores'])/len(receipt['after_scores']) - sum(receipt['before_scores'])/len(receipt['before_scores'])


def score_complete_group(state, candidates, control, expected_candidate_ids):
    ids = [r.get('trial_id') for r in candidates]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_candidate_ids):
        raise ValueError('Missing, duplicated, or unexpected candidate trial')
    ctrl_delta = validate_receipt(state, control)
    if control.get('kind') != 'ordinary_training_control':
        raise ValueError('Ordinary equal-budget control required')
    for receipt in candidates:
        if receipt['before_scores'] != control['before_scores']:
            raise ValueError('Different parent baseline evaluations')
    deltas = [validate_receipt(state, r) for r in candidates]
    gains = [d-ctrl_delta for d in deltas]
    return {'trial_ids': ids, 'deltas': deltas, 'ordinary_control_delta': ctrl_delta,
            'gains_vs_control': gains, 'advantages': standardized_advantages(deltas),
            'update_has_signal': any(abs(x) > 1e-12 for x in standardized_advantages(deltas))}


def validate_researcher_comparison(training_states, old_trials, new_trials):
    """Require newly generated actions on disjoint states, not selected old actions."""
    old = {r['state_id']: r for r in old_trials}
    new = {r['state_id']: r for r in new_trials}
    if not old or len(old) != len(old_trials) or len(new) != len(new_trials) or old.keys() != new.keys():
        raise ValueError('Researcher comparison needs paired unique states')
    if set(old) & set(training_states):
        raise ValueError('Researcher fitness reuses training states')
    for key in old:
        if old[key].get('proposal_source') != 'fresh_generation' or new[key].get('proposal_source') != 'fresh_generation':
            raise ValueError('Fitness must rerun research decisions')
        if old[key].get('proposal_artifact_hash') == new[key].get('proposal_artifact_hash'):
            # Same proposals can happen naturally; don't reject them. They simply
            # provide no proposal-difference evidence at this state.
            pass
        if old[key]['solver_parent_hash'] != new[key]['solver_parent_hash'] or old[key]['budget'] != new[key]['budget']:
            raise ValueError('Different research-fitness conditions')
        if not all(math.isfinite(r[key]['mean_teaching_delta']) for r in (old, new)):
            raise ValueError('Nonfinite research fitness')
    differences = [new[k]['mean_teaching_delta'] - old[k]['mean_teaching_delta'] for k in sorted(old)]
    mean = sum(differences)/len(differences)
    se = ((sum((x-mean)**2 for x in differences)/(len(differences)-1)) / len(differences))**.5 if len(differences)>1 else None
    return {'state_count': len(differences), 'paired_differences': differences, 'mean_difference': mean, 'standard_error_over_states': se}


def manifest():
    states = [ResearchState(f'outer_train_{i}', 'research_train',
               'REPLACE_WITH_REAL_SOLVER_PARENT_SHA256', 'REPLACE_WITH_REAL_RESEARCHER_PARENT_SHA256',
               'REPLACE_WITH_REAL_RESET_OPTIMIZER_SHA256', 'REPLACE_WITH_REAL_MEMORY_SHA256',
               f'REPLACE_WITH_REAL_INNER_DEV_{i}_SHA256', 900+i) for i in range(4)]
    return {'status': 'PLAN_ONLY_NO_TRAINING_EXECUTED',
        'model_path': '/mnt/nas3/chenqiyuan/models/Qwen/Qwen3-8B',
        'group_size': 4, 'state_count': len(states), 'inner_optimizer_steps_total': 80,
        'planned_inner_training_tokens': 4*5*8192,
        'inner_dev_episodes_per_branch': 32, 'inner_dev_branch_episodes_total': 640,
        'states': [dataclasses.asdict(s) for s in states],
        'roles': {'gpus_0_to_3':'candidate branches', 'gpu_4':'ordinary control',
                  'gpu_5':'researcher generation/update', 'gpus_6_to_7':'evaluation or time-shared capacity'},
        'blockers': ['Fill real checkpoint and dataset hashes', 'Profile long-context 8B memory',
                     'Implement independent task-family oracle', 'Implement forked trial runner',
                     'Complete real researcher update', 'Build and validate DLC entrypoint']}


def self_test():
    s = ResearchState('train_1','research_train','parent','researcher','reset','memory','dev',17)
    base = {'state_id':s.state_id, 'solver_parent_hash':'parent', 'optimizer_initial_state_hash':'reset',
      'memory_snapshot_hash':'memory','inner_dev_hash':'dev','seed':17,
      'optimizer_steps':4,'generated_training_tokens':8192,'status':'complete',
      'child_checkpoint_hash':'child','before_scores':[0,0,1,1], 'after_scores':[1,0,1,1],
      'training_receipt_path':'SYNTHETIC_NOT_REAL','eval_receipt_path':'SYNTHETIC_NOT_REAL','action_path':'SYNTHETIC_NOT_REAL'}
    passed=[]
    def rejected(name, fn):
        try: fn()
        except ValueError: passed.append(name)
        else: raise AssertionError(f'Expected rejection: {name}')
    for field,value in [('solver_parent_hash','foreign'),('optimizer_initial_state_hash','warm_optimizer'),
      ('memory_snapshot_hash','changed_mid_group'),('inner_dev_hash','different_panel'),('seed',18),
      ('generated_training_tokens',4096),('optimizer_steps',5),('child_checkpoint_hash','parent'),('status','infra_failed')]:
        r=copy.deepcopy(base);r[field]=value
        rejected('reject_'+field, lambda r=r: validate_receipt(s,r))
    ctrl=copy.deepcopy(base);ctrl.update(kind='ordinary_training_control',after_scores=[0,0,1,1])
    candidates=[]
    for i,after in enumerate([[1,0,1,1],[0,0,1,1],[1,1,1,1],[0,0,0,1]]):
        r=copy.deepcopy(base);r.update(trial_id=f'candidate_{i}',after_scores=after);candidates.append(r)
    scored=score_complete_group(s,candidates,ctrl,[f'candidate_{i}' for i in range(4)])
    assert max(abs(a-b) for a,b in zip(standardized_advantages(scored['deltas']),standardized_advantages(scored['gains_vs_control'])))<1e-12
    passed.append('common_control_cancels')
    rejected('reject_missing_branch',lambda:score_complete_group(s,candidates[:3],ctrl,[f'candidate_{i}' for i in range(4)]))
    rejected('reject_split_overlap',lambda:validate_split_ids({'train':['a'],'inner_dev':['a']}))
    validate_split_ids({'train':['a'],'inner_dev':['b'],'research_dev':['c'],'final':['d']});passed.append('valid_split')
    old=[{'state_id':'new_1','proposal_source':'fresh_generation','proposal_artifact_hash':'old',
          'solver_parent_hash':'parent2','budget':8192,'mean_teaching_delta':0.0}]
    new=copy.deepcopy(old);new[0].update(proposal_artifact_hash='new',mean_teaching_delta=.125)
    comp=validate_researcher_comparison(['train_1'],old,new);assert comp['mean_difference']==.125;passed.append('paired_fresh_state_fitness')
    rejected('reject_fitness_state_reuse',lambda:validate_researcher_comparison(['new_1'],old,new))
    stale=copy.deepcopy(new);stale[0]['proposal_source']='reused_best_intervention'
    rejected('reject_reused_best_intervention',lambda:validate_researcher_comparison(['train_1'],old,stale))
    return {'status':'CPU_CONTRACT_CHECKS_ONLY_SYNTHETIC_RECEIPTS', 'passed_count':len(passed), 'passed':passed,
            'model_calls':0,'optimizer_steps':0,'dlc_launches':0,
            'notes':'Structural checks pass. No training, gain, or research-policy fitness is measured.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();data=self_test() if args.self_test else manifest()
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({'artifact':str(args.output),'status':data['status'],'passed_count':data.get('passed_count')}))

if __name__=='__main__':main()
