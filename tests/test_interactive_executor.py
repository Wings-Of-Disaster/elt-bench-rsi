import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

MODULE = Path(__file__).parents[1] / 'scripts/interactive_executor.py'
spec = importlib.util.spec_from_file_location('interactive_executor', MODULE)
executor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(executor)


def snapshot(tmp_path):
    root = tmp_path / 'code'
    project = root / 'elt_bench_fixture'
    (project / 'scripts').mkdir(parents=True)
    (project / 'dlc').mkdir()
    script = project / 'scripts/run_teaching_rsi.py'
    script.write_text('import sys,time\nprint(sys.argv[1], flush=True)\n'
                      'if sys.argv[1].startswith("sleep="): time.sleep(float(sys.argv[1].split("=",1)[1]))\n'
                      'raise SystemExit(int(sys.argv[2]))\n')
    manifest = project / 'dlc/snapshot_manifest.json'
    manifest.write_text(json.dumps({'files': [{'path': 'scripts/run_teaching_rsi.py',
        'bytes': script.stat().st_size, 'sha256': hashlib.sha256(script.read_bytes()).hexdigest()}]}))
    request = {'id': '00-first', 'snapshot': str(project),
               'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
               'script': 'scripts/run_teaching_rsi.py', 'args': ['hello', '0'], 'timeout_seconds': 2}
    return root, project, request


def test_success_failure_and_next_request_share_one_executor(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    for ident, code in [('00-first', '0'), ('01-failed', '3'), ('02-later', '0')]:
        packet = {**request, 'id': ident, 'args': [ident, code]}
        (control / 'pending' / (ident + '.json')).write_text(json.dumps(packet))
    executor.run(control, allowed, seconds=1, interval=.02)
    results = {p.stem: json.loads(p.read_text()) for p in (control / 'results').glob('*.json')}
    assert results['00-first']['status'] == results['02-later']['status'] == 'completed'
    assert results['01-failed']['status'] == 'failed'
    assert results['01-failed']['exit_code'] == 3
    assert json.loads((control / 'heartbeat.json').read_text())['status'] == 'stopped'
    # Once claimed, a duplicate must not execute a second time.
    # Simulate an explicitly new allocation while preserving the execution journal.
    (control / 'allocation_lease.json').unlink()
    (control / 'pending/00-first.json').write_text(json.dumps(request))
    executor.run(control, allowed, seconds=.1, interval=.02)
    assert json.loads((control / 'results/00-first.rejected.json').read_text())['status'] == 'rejected'
    assert (control / 'logs/00-first.log').read_text().count('00-first') == 1


def test_snapshot_changes_and_unreviewed_entrypoint_are_rejected(tmp_path):
    allowed, project, request = snapshot(tmp_path)
    with pytest.raises(ValueError, match='entrypoint'):
        executor.verify_request({**request, 'script': 'scripts/other.py'}, allowed)
    (project / 'scripts/run_teaching_rsi.py').write_text('print("changed")\n')
    with pytest.raises(ValueError, match='size|bytes'):
        executor.verify_request(request, allowed)


def test_request_outside_code_root_is_rejected(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    with pytest.raises(ValueError, match='outside'):
        executor.verify_request({**request, 'snapshot': str(tmp_path)}, allowed)


def test_stop_marker_exits_without_starting_queued_jobs(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    (control / 'pending/00-first.json').write_text(json.dumps(request))
    (control / 'STOP_EXECUTOR').touch()
    executor.run(control, allowed, seconds=2, interval=.02)
    assert (control / 'pending/00-first.json').exists()
    assert not list((control / 'results').glob('*.json'))


def test_allocation_deadline_bounds_long_request_and_restart_does_not_extend_it(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    packet = {**request, 'args': ['sleep=20', '0'], 'timeout_seconds': 30}
    (control / 'pending/00-first.json').write_text(json.dumps(packet))
    started = time.monotonic()
    executor.run(control, allowed, seconds=.25, interval=.02)
    assert time.monotonic() - started < 3
    result = json.loads((control / 'results/00-first.json').read_text())
    assert result['status'] == 'failed' and result['exit_code'] != 0
    lease = (control / 'allocation_lease.json').read_text()
    started = time.monotonic()
    executor.run(control, allowed, seconds=1000, interval=.02)
    assert time.monotonic() - started < .2
    assert (control / 'allocation_lease.json').read_text() == lease


def test_crash_restart_observes_live_child_without_rerunning_it(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    (control / 'pending/00-first.json').write_text(json.dumps({**request, 'args': ['sleep=.6', '0']}))
    parent = subprocess.Popen([sys.executable, str(MODULE), '--root', str(control),
                               '--allowed-code-root', str(allowed), '--seconds', '2', '--interval', '.02'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    receipt = control / 'results/00-first.json'
    until = time.monotonic() + 3
    while not receipt.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert receipt.exists()
    record = json.loads(receipt.read_text())
    assert executor.active_record(record)
    parent.kill()
    parent.wait(timeout=3)
    (control / 'pending/01-later.json').write_text(json.dumps({**request, 'id': '01-later', 'args': ['next', '0']}))
    try:
        executor.run(control, allowed, seconds=20, interval=.02)
    finally:
        if executor.active_record(record):
            os.killpg(record['pid'], signal.SIGKILL)
    assert (control / 'logs/00-first.log').read_text().count('sleep=.6') == 1
    assert json.loads(receipt.read_text())['status'] == 'finished_after_executor_restart'
    assert json.loads((control / 'results/01-later.json').read_text())['status'] == 'completed'


def test_untracked_claim_holds_further_jobs_for_inspection(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'claimed').mkdir(parents=True)
    (control / 'pending').mkdir()
    (control / 'claimed/old.json').write_text(json.dumps(request))
    (control / 'pending/00-first.json').write_text(json.dumps(request))
    executor.run(control, allowed, seconds=.1, interval=.02)
    assert (control / 'pending/00-first.json').exists()
    assert not (control / 'logs/00-first.log').exists()


def test_cancel_current_preserves_executor_and_runs_next_request(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    (control / 'pending/00-first.json').write_text(json.dumps({**request, 'args': ['sleep=20', '0']}))
    (control / 'pending/01-next.json').write_text(json.dumps({**request, 'id': '01-next', 'args': ['next', '0']}))
    timer = threading.Timer(.15, lambda: (control / 'CANCEL_CURRENT').touch())
    timer.start()
    try:
        executor.run(control, allowed, seconds=.6, interval=.02)
    finally:
        timer.join()
    assert json.loads((control / 'results/00-first.json').read_text())['exit_code'] != 0
    assert json.loads((control / 'results/01-next.json').read_text())['status'] == 'completed'


def test_sigterm_cleans_up_only_its_own_training_group(tmp_path):
    allowed, _, request = snapshot(tmp_path)
    control = tmp_path / 'control'
    (control / 'pending').mkdir(parents=True)
    (control / 'pending/00-first.json').write_text(json.dumps({**request, 'args': ['sleep=20', '0']}))
    parent = subprocess.Popen([sys.executable, str(MODULE), '--root', str(control),
                               '--allowed-code-root', str(allowed), '--seconds', '10', '--interval', '.02'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    receipt = control / 'results/00-first.json'
    until = time.monotonic() + 3
    while not receipt.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert receipt.exists()
    record = json.loads(receipt.read_text())
    parent.terminate()
    parent.wait(timeout=5)
    assert not executor.active_record(record)
    assert json.loads(receipt.read_text())['status'] == 'executor_stopped'
