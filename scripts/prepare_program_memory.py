"""Reproduce execution-verified TRAIN program memories from saved model outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from elt_rlvr.curriculum_tasks import make_curriculum_task
from elt_rlvr.procedural_memory import replay_memory_bundle
from elt_rlvr.teaching_trials import save_bundle

p = argparse.ArgumentParser()
p.add_argument('--model', required=True, help='Local tokenizer directory for the generating model')
p.add_argument('--sources', type=Path, default=Path(__file__).resolve().parents[1]/'fixtures/program_memory_sources.json')
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
payload = json.loads(a.sources.read_text())
if payload['schema_version'] != 1 or {r['role'] for r in payload['courses']} != {'A','B','O'}:
    raise ValueError('Exactly three explicitly sourced program memories required')
a.output.mkdir(parents=True, exist_ok=False)
tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
rows = []
for spec in payload['courses']:
    task = make_curriculum_task(spec['family'], 'train', spec['source_seed'], variant=spec['source_variant'])
    if task.name != spec['original_task']:
        raise ValueError('Model program belongs to a different source task')
    targets = [make_curriculum_task(spec['family'], 'train', spec['replay_seed_start']+i) for i in range(spec['replay_tasks'])]
    bundle = replay_memory_bundle(task, spec['pipeline'], targets, tok, spec['role'], spec['original_trace_sha256'], a.output/spec['role'])
    save_bundle(bundle, a.output/(spec['role']+'.json'))
    rows.append({'role': spec['role'], 'bundle_sha256': bundle.sha256, 'samples': len(bundle.samples), 'verified_train_instances': len(targets)})
(a.output/'manifest.json').write_text(json.dumps({'source_file_sha256': hashlib.sha256(a.sources.read_bytes()).hexdigest(), 'teacher': payload['teacher_model'], 'program_logic': 'original model outputs; identifier-only rebinding', 'heldout_used': False, 'courses': rows}, indent=2)+'\n')
print(json.dumps(rows, indent=2))
