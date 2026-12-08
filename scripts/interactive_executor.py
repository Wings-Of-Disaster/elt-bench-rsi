#!/usr/bin/env python3
"""Persistent single-node DLC executor driven by reviewed requests on shared NAS."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def process_identity(pid):
    """Linux start ticks prevent confusing a reused PID with our training process."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def active_record(record):
    return (record.get("hostname") == socket.gethostname()
            and record.get("process_start_ticks") is not None
            and process_identity(record.get("pid")) == record["process_start_ticks"])


def terminate_owned(record):
    if not active_record(record):
        return
    os.killpg(record["pid"], signal.SIGTERM)
    until = time.monotonic() + 15
    while active_record(record) and time.monotonic() < until:
        time.sleep(.1)
    if active_record(record):
        os.killpg(record["pid"], signal.SIGKILL)


def verify_request(request, allowed_root):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", request["id"]):
        raise ValueError("Invalid request id")
    snapshot = Path(request["snapshot"]).resolve()
    allowed_root = Path(allowed_root).resolve()
    if snapshot.parent != allowed_root or not snapshot.name.startswith("elt_bench_"):
        raise ValueError("Request snapshot outside ELT code directory")
    manifest = snapshot / "dlc/snapshot_manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != request["manifest_sha256"]:
        raise ValueError("Request manifest digest mismatch")
    entries = json.loads(manifest.read_text())["files"]
    indexed = set()
    for row in entries:
        path = (snapshot / row["path"]).resolve()
        if snapshot not in path.parents or not path.is_file():
            raise ValueError("Invalid snapshot file")
        if path.stat().st_size != row["bytes"]:
            raise ValueError("Snapshot size mismatch")
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        if h.hexdigest() != row["sha256"]:
            raise ValueError("Snapshot bytes changed")
        indexed.add(row["path"])
    script = request["script"]
    if script not in {"scripts/run_parallel_teaching_rsi.py", "scripts/run_teaching_rsi.py"} or script not in indexed:
        raise ValueError("Unreviewed training entrypoint")
    args = request["args"]
    if not isinstance(args, list) or not all(isinstance(a, str) and "\x00" not in a for a in args):
        raise ValueError("Argument list required")
    timeout = request.get("timeout_seconds", 12 * 3600)
    if type(timeout) is not int or not 1 <= timeout <= 48 * 3600:
        raise ValueError("Invalid request timeout")
    return snapshot, [sys.executable, "-u", str(snapshot / script), *args], timeout


def run(root, allowed_root, *, seconds=72 * 3600, interval=5):
    root = Path(root).resolve()
    for name in ("pending", "claimed", "results", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    with (root / "executor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An executor already owns this control directory")
        lease_file = root / "allocation_lease.json"
        if not lease_file.exists():
            write_json(lease_file, {"started_at": now(), "expires_unix": time.time() + seconds,
                                    "requested_seconds": seconds})
        lease = json.loads(lease_file.read_text())
        remaining = max(0, lease["expires_unix"] - time.time())
        end = time.monotonic() + remaining
        child = None
        item = None
        log = None
        deadline = None
        recovered = None
        unknown_claims = []
        # A restart never reruns a claimed request. A still-live, identity-bound
        # training process is observed until it finishes before accepting work.
        for claimed in sorted((root / "claimed").glob("*.json")):
            if claimed.name.endswith(".rejected.json"):
                continue
            receipt_file = root / "results" / claimed.name
            if not receipt_file.exists():
                unknown_claims.append(claimed.stem)
                continue
            try:
                receipt = json.loads(receipt_file.read_text())
            except (OSError, ValueError):
                unknown_claims.append(claimed.stem)
                continue
            if receipt.get("status") != "running":
                continue
            if active_record(receipt):
                if recovered is not None:
                    raise RuntimeError("Multiple live prior requests require inspection")
                recovered = receipt
                deadline = min(end, time.monotonic() + max(0, receipt["deadline_unix"] - time.time()))
            else:
                write_json(receipt_file, {**receipt, "status": "interrupted", "finished_at": now(),
                                          "exit_code": None, "reason": "prior executor stopped; process no longer live"})
        try:
            while time.monotonic() < end or child is not None or recovered is not None:
                if recovered is not None:
                    if active_record(recovered) and (time.monotonic() >= deadline or (root / "CANCEL_CURRENT").exists()):
                        terminate_owned(recovered)
                    if not active_record(recovered):
                        write_json(root / "results" / (recovered["id"] + ".json"),
                                   {**recovered, "status": "finished_after_executor_restart",
                                    "finished_at": now(), "exit_code": None,
                                    "reason": "orphan process ended; inspect its execution artifacts"})
                        recovered = None
                        (root / "CANCEL_CURRENT").unlink(missing_ok=True)
                if child is not None:
                    code = child.poll()
                    if code is None and (time.monotonic() > deadline or (root / "CANCEL_CURRENT").exists()):
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            code = child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            code = child.wait(timeout=15)
                    if code is not None:
                        write_json(root / "results" / (item["id"] + ".json"),
                                   {"id": item["id"], "finished_at": now(), "exit_code": code,
                                    "status": "completed" if code == 0 else "failed"})
                        log.close()
                        child = log = item = None
                        (root / "CANCEL_CURRENT").unlink(missing_ok=True)
                stopping = (root / "STOP_EXECUTOR").exists() or time.monotonic() >= end
                if stopping and child is None and recovered is None:
                    break
                if child is None and recovered is None:
                    (root / "CANCEL_CURRENT").unlink(missing_ok=True)
                if child is None and recovered is None and not stopping and not unknown_claims:
                    for request_file in sorted((root / "pending").glob("*.json")):
                        try:
                            request = json.loads(request_file.read_text())
                            snapshot, command, timeout = verify_request(request, allowed_root)
                            ident = request["id"]
                            if request_file.stem != ident:
                                raise ValueError("Request filename differs from id")
                            if (root / "claimed" / request_file.name).exists() or (root / "results" / request_file.name).exists():
                                raise ValueError("Duplicate request id")
                            os.rename(request_file, root / "claimed" / request_file.name)
                            env = {**os.environ, "PYTHONPATH": str(snapshot / "src"),
                                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                            log = (root / "logs" / (ident + ".log")).open("ab", buffering=0)
                            child = subprocess.Popen(command, cwd=snapshot, env=env,
                                                     stdin=subprocess.DEVNULL, stdout=log,
                                                     stderr=subprocess.STDOUT, start_new_session=True)
                            item = request
                            deadline = min(time.monotonic() + timeout, end)
                            write_json(root / "results" / (ident + ".json"),
                                       {"id": ident, "status": "running", "pid": child.pid,
                                        "hostname": socket.gethostname(),
                                        "process_start_ticks": process_identity(child.pid),
                                        "deadline_unix": time.time() + max(0, deadline - time.monotonic()),
                                        "started_at": now(), "snapshot_sha256": request["manifest_sha256"]})
                            break
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            write_json(root / "results" / (request_file.stem + ".rejected.json"),
                                       {"status": "rejected", "at": now(), "reason": str(exc)})
                            if request_file.exists():
                                os.rename(request_file, root / "claimed" / (request_file.stem + ".rejected.json"))
                            elif child is None and (root / "claimed" / request_file.name).exists():
                                write_json(root / "results" / request_file.name,
                                           {"id": request_file.stem, "status": "failed_to_launch",
                                            "finished_at": now(), "reason": str(exc)})
                            if child is None and log is not None:
                                log.close()
                                log = None
                write_json(root / "heartbeat.json", {"at": now(), "pid": os.getpid(),
                           "status": ("running_job" if child else "observing_recovered_job" if recovered
                                      else "untracked_claim_hold" if unknown_claims else "idle_ready"),
                           "job": item["id"] if item else recovered["id"] if recovered else None,
                           "unknown_claims": unknown_claims,
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "image-assigned"),
                           "remaining_seconds": max(0, int(end - time.monotonic()))})
                time.sleep(min(interval, max(.001, end - time.monotonic())))
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=15)
                write_json(root / "results" / (item["id"] + ".json"),
                           {"id": item["id"], "status": "executor_stopped", "at": now(),
                            "exit_code": child.returncode})
            if log is not None:
                log.close()
            if recovered is not None:
                terminate_owned(recovered)
            write_json(root / "heartbeat.json", {"at": now(), "pid": os.getpid(), "status": "stopped"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--allowed-code-root", type=Path, default=Path("/mnt/nas3/liuge/dlc/code"))
    parser.add_argument("--seconds", type=int, default=72 * 3600)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    if args.seconds <= 0 or args.interval <= 0:
        parser.error("Positive duration and interval required")
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Executor received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    run(args.root, args.allowed_code_root, seconds=args.seconds, interval=args.interval)
