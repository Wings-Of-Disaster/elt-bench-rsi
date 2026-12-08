"""Exercise real prepare-only parent/child CLIs without model or GPU access."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EvaluationBatchCLITests(unittest.TestCase):
    def run_prepare(self, output, *extra):
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), CUDA_VISIBLE_DEVICES='0,1')
        return subprocess.run([
            sys.executable, str(ROOT / 'scripts/run_parallel_teaching_rsi.py'),
            '--model', str(output.parent / 'no-model-loaded'), '--output', str(output),
            '--workers', '2', '--per-family', '1', '--probe-per-family', '1',
            '--prepare-only', *extra], env=env, capture_output=True, text=True, timeout=60)

    def check_manifests(self, root, expected):
        plan = json.loads((root / 'parallel_plan.json').read_text())
        self.assertEqual(plan['evaluation_batch_size'], expected)
        manifests = list(root.glob('seed_*/manifest.json'))
        self.assertEqual(len(manifests), 2)
        for path in manifests:
            self.assertEqual(json.loads(path.read_text())['evaluation_batch_size'], expected)
        summary = json.loads((root / 'parallel_summary.json').read_text())
        self.assertEqual(summary['status'], 'prepared_no_model_calls')
        self.assertEqual(summary['active_gpus'], 0)
        self.assertEqual(summary['optimizer_steps'], 0)

    def test_explicit_batch_reaches_both_real_worker_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'explicit'
            result = self.run_prepare(out, '--eval-batch-size', '16')
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.check_manifests(out, 16)

    def test_historical_default_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'default'
            result = self.run_prepare(out)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.check_manifests(out, 1)

    def test_zero_batch_is_rejected_before_workers_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'invalid'
            result = self.run_prepare(out, '--eval-batch-size', '0')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Positive training and evaluation counts', result.stderr)
            self.assertFalse(out.exists())
