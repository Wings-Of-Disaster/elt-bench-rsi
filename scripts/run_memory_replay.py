"""Reproduce the frozen 64-update execution-verified program-memory learner."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from elt_rlvr.local_train import LocalPolicy
from elt_rlvr.teaching_trials import TrialBudget, load_bundle, train_slot

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--memory', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--seed', type=int, default=71)
p.add_argument('--index', type=int)
p.add_argument('--audit', action='store_true')
a = p.parse_args()
if a.index is not None:
    a.seed = [71,83,97,109,113,127,139,151][a.index]
a.output.mkdir(parents=True, exist_ok=False)
policy = LocalPolicy(a.model, memory_fraction=.8, seed=a.seed)
bundles = {role: load_bundle(a.memory/(role+'.json')) for role in ('A','B')}
parent_hash = policy.parameter_digest()
optimizer = policy.torch.optim.AdamW(policy.params.values(), lr=1e-4, weight_decay=0)
construction = train_slot(policy, bundles['A'], optimizer, TrialBudget(tokens_per_slot=32768, updates_per_slot=32, learning_rate=1e-4))
constructed_hash = policy.parameter_digest()
policy.torch.save(policy.state(), a.output/'constructed_state.pt')
# Match the independent intervention protocol: reset the optimizer at its parent.
optimizer = policy.torch.optim.AdamW(policy.params.values(), lr=1e-4, weight_decay=0)
updates = []
for role in ('A','B'):
    updates.extend(train_slot(policy, bundles[role], optimizer, TrialBudget(tokens_per_slot=16384, updates_per_slot=16, learning_rate=1e-4)))
policy.model.save_pretrained(a.output/'adapter')
policy.torch.save(policy.state(), a.output/'child_state.pt')
result = {'finished_at': datetime.now(timezone.utc).isoformat(), 'seed': a.seed, 'model': a.model, 'parent_adapter_sha256': parent_hash, 'constructed_adapter_sha256': constructed_hash, 'child_adapter_sha256': policy.parameter_digest(), 'construction_optimizer_steps': len(construction), 'menu_optimizer_steps': len(updates), 'total_optimizer_steps': len(construction)+len(updates), 'total_supervised_tokens': sum(x['assistant_tokens'] for x in construction+updates), 'bundle_sha256': {r:b.sha256 for r,b in bundles.items()}, 'official_data_read': False, 'heldout_used_for_training': False, 'tinker_optimizer_steps': 0}
(a.output/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))

if a.audit:
    from elt_rlvr.curriculum_tasks import FAMILIES, make_curriculum_task, task_digest
    from elt_rlvr.local_train import collect, close
    from elt_rlvr.teaching_trials import execution_summary, digest
    rows = []
    tasks = []
    for pair in range(4):
        panel = [make_curriculum_task(f, 'final_audit', 890000+pair*4+i) for f in FAMILIES for i in range(4)]
        tasks.extend(panel)
        for at in range(0,len(panel),8):
            episodes, receipt = collect(policy, panel[at:at+8], a.output/'audit'/str(pair)/str(at), max_turns=10, max_tokens=512, context_tokens=8192, source_profiles=True)
            rows.extend(receipt)
            close(episodes)
    assert policy.parameter_digest() == result['child_adapter_sha256']
    result.update(status='memory_replicate_complete', index=a.index, overall=execution_summary(rows), by_family={f:execution_summary([r for r in rows if f in r['task']]) for f in FAMILIES}, rows=rows, panel_sha256=digest([task_digest(t) for t in tasks]), optimizer_steps=len(construction)+len(updates), researcher_steps=0, official_data_read=False, model_seed_unit='LoRA initialization; shared pretrained backbone and fixed data', finished_at=datetime.now(timezone.utc).isoformat())
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'memory_replicate_complete','seed':a.seed,'optimizer_steps':result['optimizer_steps'],'success':result['overall']['success_rate']}),flush=True)
