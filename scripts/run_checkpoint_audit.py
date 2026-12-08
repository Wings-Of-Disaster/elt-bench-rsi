"""Paired, independently seeded final-audit execution of a frozen learner."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from elt_rlvr.local_train import LocalPolicy, collect, close
from elt_rlvr.curriculum_tasks import FAMILIES, make_curriculum_task, task_digest
from elt_rlvr.teaching_trials import execution_summary, digest

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--candidate', type=Path, required=True)
p.add_argument('--base', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--index', type=int, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
t0 = time.monotonic()

def report(event, **values):
    row = {'at': datetime.now(timezone.utc).isoformat(), 'wall_seconds': time.monotonic()-t0, 'event': event, **values}
    with (a.output/'performance.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)

pair, trained = a.index//2, a.index%2 == 1
source = a.candidate if trained else a.base
checkpoint_sha = hashlib.sha256(source.read_bytes()).hexdigest()
policy = LocalPolicy(a.model, memory_fraction=.8, seed=71, report=report)
policy.restore(policy.torch.load(source, map_location='cpu', weights_only=True))
parameters_sha = policy.parameter_digest()
assert all(bool(policy.torch.isfinite(v).all()) for v in policy.params.values())
panel = [make_curriculum_task(f, 'final_audit', 890000+pair*4+i) for f in FAMILIES for i in range(4)]
manifest = {'candidate_frozen_before_audit': True, 'kind': 'candidate' if trained else 'base', 'pair': pair, 'checkpoint': str(source), 'checkpoint_file_sha256': checkpoint_sha, 'adapter_parameter_sha256': parameters_sha, 'panel_sha256': digest([task_digest(t) for t in panel]), 'split': 'final_audit', 'optimizer_steps': 0, 'official_data_read': False, 'evaluation_batch_size': 8, 'started_at': datetime.now(timezone.utc).isoformat()}
(a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
rows = []
for at in range(0, len(panel), 8):
    episodes, summary = collect(policy, panel[at:at+8], a.output/'evaluation'/str(at), max_turns=10, max_tokens=512, context_tokens=8192, source_profiles=True)
    rows.extend(summary)
    close(episodes)
if trained and pair == 0:
    policy.model.save_pretrained(a.output/'adapter')
    report('adapter_exported', parameter_count=sum(x.numel() for x in policy.params.values()), adapter_parameter_sha256=parameters_sha)
result = {**manifest, 'status': 'checkpoint_audited', 'rows': rows, 'by_family': {f: execution_summary([r for r in rows if f in r['task']]) for f in FAMILIES}, 'overall': execution_summary(rows), 'finished_at': datetime.now(timezone.utc).isoformat(), 'wall_seconds': time.monotonic()-t0}
(a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
report('checkpoint_audit_complete', kind=manifest['kind'], pair=pair, exact_success=result['overall']['success_rate'], mean_task_reward=result['overall']['mean_task_reward'])
