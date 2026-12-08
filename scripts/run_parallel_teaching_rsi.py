#!/usr/bin/env python3
"""Independent, execution-verified RSI repetitions on explicitly assigned GPUs."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

from elt_rlvr.teaching_trials import validate_group_for_researcher

SEEDS = (71, 83, 97, 109, 127, 139, 151, 167)


def aggregate_runs(root: Path, seeds):
    """Read actual child artifacts; incomplete or corrupted runs remain failures."""
    complete, incomplete = [], []
    for index, seed in enumerate(seeds):
        try:
            matches = list(root.glob(f'seed_{seed}_gpu_*'))
            if len(matches) != 1:
                raise ValueError('Exactly one actual worker directory per seed required')
            directory = matches[0]
            manifest = json.loads((directory / "manifest.json").read_text())
            evidence = Path(manifest.get("learner_trials_root", directory))
            if "fresh_state_researcher_comparison" not in manifest["phases_executed"]:
                raise ValueError("Fresh-state comparison not completed")
            group = json.loads((evidence / "trials/result.json").read_text())
            validate_group_for_researcher(group)
            for arm in manifest.get("researcher_training_arms", []):
                extra_folder = evidence / "researcher_training_states" / arm
                extra = json.loads((extra_folder / "trials/result.json").read_text())
                state = json.loads((extra_folder / "research_state.json").read_text())
                validate_group_for_researcher(extra)
                from elt_rlvr.teaching_trials import digest
                if extra["state_sha256"] != digest(state) or extra["parent_sha256"] != state["checkpoint_sha256"]:
                    raise ValueError("Additional research state differs from actual learner")
            fresh_groups = {}
            for arm in ("A0", "0B"):
                fresh = json.loads((evidence / "fresh_state_fitness" / arm / "trials/result.json").read_text())
                rewards = validate_group_for_researcher(fresh)
                fresh_groups[fresh["state_sha256"]] = (fresh, rewards)
            update = json.loads((directory / "researcher_update.json").read_text())
            fitness = json.loads((directory / "researcher_fitness.json").read_text())
            if fitness["status"] != "fresh_state_comparison_complete":
                raise ValueError("Incomplete researcher fitness")
            if fitness["state_count"] != 2 or fitness["unique_learner_checkpoints"] != 2:
                raise ValueError("Two distinct fresh learner checkpoints required")
            difference = float(fitness["mean_paired_difference"])
            if not math.isfinite(difference):
                raise ValueError("Nonfinite fitness")
            if len(fitness["comparisons"]) != 2 or len(fresh_groups) != 2:
                raise ValueError("Missing fresh-state trial groups")
            verified_differences = []
            for comparison in fitness["comparisons"]:
                fresh, rewards = fresh_groups[comparison["state_sha256"]]
                if comparison["learner_parent_sha256"] != fresh["parent_sha256"]:
                    raise ValueError("Fresh comparison differs from the actual learner")
                expectations = {}
                for label in ("parent", "candidate"):
                    probabilities = comparison["choices"][label]["probabilities"]
                    if (len(probabilities) != 4 or any(not math.isfinite(p) or p < 0 for p in probabilities)
                            or not math.isclose(sum(probabilities), 1., abs_tol=1e-5)):
                        raise ValueError("Invalid research policy distribution")
                    expectations[label] = sum(p * rewards[a] for p, a in
                                              zip(probabilities, ("00", "A0", "0B", "AB")))
                verified_differences.append(expectations["candidate"] - expectations["parent"])
            if not math.isclose(sum(verified_differences) / 2, difference, abs_tol=1e-8):
                raise ValueError("Reported gain differs from execution-derived gain")
            complete.append({"seed": seed, "gpu_index": int(directory.name.rsplit("_",1)[1]),
                             "researcher_optimizer_steps": update["optimizer_steps"],
                             "inner_reward_has_signal": group["outer_reward_has_signal"],
                             "fresh_expected_gain": difference,
                             "fresh_capability_profiles": fitness["unique_capability_profiles"],
                             "base_checkpoint_sha256": manifest["base_checkpoint_sha256"]})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            incomplete.append({"seed": seed, "exception_type": type(exc).__name__})
    values = [r["fresh_expected_gain"] for r in complete]
    mean = sum(values) / len(values) if values else None
    interval = None
    if len(values) >= 2:
        rng = random.Random(20261205)
        boot = sorted(sum(rng.choice(values) for _ in values) / len(values)
                      for _ in range(2000))
        interval = [boot[49], boot[1949]]
    return {"status": "complete" if not incomplete else "incomplete",
            "planned_repetitions": len(seeds), "completed_repetitions": len(complete),
            "runs": complete, "incomplete_runs": incomplete,
            "seed_mean_fresh_expected_gain": mean,
            "seed_bootstrap_95_interval": interval,
            "seeds_with_researcher_update": sum(r["researcher_optimizer_steps"] > 0 for r in complete),
            "uncertainty_unit": "independent model/sampling seed on a fixed evaluation panel",
            "researcher_promoted": False, "official_elt_rollout": False,
            "tinker_optimizer_steps": 0}


def main():
    if '--audit-v2' in sys.argv:
        import runpy
        sys.argv.remove('--audit-v2')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_audit_v2.py')), run_name='__main__')
        return 0
    if '--successor-teacher-quality' in sys.argv:
        import runpy
        sys.argv.remove('--successor-teacher-quality')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_successor_teachers.py')), run_name='__main__')
        return 0
    if '--generation2-student-pilot' in sys.argv:
        import runpy
        sys.argv.remove('--generation2-student-pilot')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_generation2_student.py')), run_name='__main__')
        return 0
    if '--strong-teacher-admission' in sys.argv:
        import runpy
        sys.argv.remove('--strong-teacher-admission')
        runpy.run_path(str(Path(__file__).with_name('run_strong_teacher_admission.py')), run_name='__main__')
        return 0
    if '--generation2-format-smoke' in sys.argv:
        import runpy
        sys.argv.remove('--generation2-format-smoke')
        runpy.run_path(str(Path(__file__).with_name('run_generation2_format_smoke.py')), run_name='__main__')
        return 0
    if '--generation2-repair-pilot' in sys.argv:
        import runpy
        sys.argv.remove('--generation2-repair-pilot')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_generation2_repair.py')), run_name='__main__')
        return 0
    if '--generation2-teacher-pilot' in sys.argv:
        import runpy
        sys.argv.remove('--generation2-teacher-pilot')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_generation2_teacher.py')), run_name='__main__')
        return 0
    if '--alignment-transfer-probe' in sys.argv:
        import runpy
        sys.argv.remove('--alignment-transfer-probe')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_alignment_probe.py')), run_name='__main__')
        return 0
    if '--memory-state-pilot' in sys.argv:
        import runpy
        sys.argv.remove('--memory-state-pilot')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_memory_states.py')), run_name='__main__')
        return 0
    if '--orthogonal-construction-pilot' in sys.argv:
        import runpy
        sys.argv.remove('--orthogonal-construction-pilot')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_orthogonal_pilot.py')), run_name='__main__')
        return 0
    if '--protocol-recovery-probe' in sys.argv:
        import runpy
        sys.argv.remove('--protocol-recovery-probe')
        runpy.run_path(str(Path(__file__).with_name('run_parallel_protocol_probe.py')), run_name='__main__')
        return 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS)
    parser.add_argument('--gpu-indices', nargs='+', type=int,
                        help='Select positions from the currently assigned visible devices')
    parser.add_argument("--memory-fraction", type=float, default=.75)
    parser.add_argument("--tokens-per-slot", type=int, default=2048)
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--probe-per-family", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=1,
                        help="Concurrent learner evaluation episodes per GPU; benchmark before increasing")
    parser.add_argument("--updates-per-slot", type=int, default=2)
    parser.add_argument("--researcher-steps-per-state", type=int, default=1)
    parser.add_argument("--researcher-training-arms", nargs="*", choices=("00", "AB"), default=[])
    parser.add_argument("--exclude-failed-teaching-actions", action="store_true")
    parser.add_argument("--state-conditioning-diagnostic", action="store_true")
    parser.add_argument("--teaching-contract-checks", action="store_true")
    parser.add_argument("--teaching-only", action="store_true")
    parser.add_argument("--teacher-thinking", action="store_true")
    parser.add_argument('--teacher-feedback-style', choices=('full', 'compact'), default='full')
    parser.add_argument('--teacher-feedback-from', type=Path)
    parser.add_argument("--teaching-attempts", type=int, default=6)
    parser.add_argument("--researcher-only-from", type=Path)
    parser.add_argument("--calibrate-menu-prior", action="store_true")
    parser.add_argument("--menu-temperature", type=float, default=1.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= len(SEEDS):
        parser.error("Workers must be between one and eight")
    if min(args.per_family, args.probe_per_family, args.updates_per_slot, args.researcher_steps_per_state,
           args.teaching_attempts, args.eval_batch_size) < 1:
        parser.error("Positive training and evaluation counts required")
    seeds = tuple(args.seeds) if args.seeds else SEEDS[:args.workers]
    if len(seeds) != args.workers or len(set(seeds)) != len(seeds):
        parser.error('Distinct explicit seeds must match worker count')
    root = args.output.resolve()
    if args.collect_only:
        summary = aggregate_runs(root, seeds)
        (root / "parallel_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        return 0 if summary["status"] == "complete" else 1
    if root.exists() and any(root.iterdir()):
        parser.error("Choose a new empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    devices = [d.strip() for d in devices if d.strip()]
    if not devices:
        count = max(args.gpu_indices) + 1 if args.gpu_indices else args.workers
        devices = [str(i) for i in range(count)]
    if args.gpu_indices is not None:
        if (len(args.gpu_indices) != args.workers or len(set(args.gpu_indices)) != args.workers
                or any(i < 0 or i >= len(devices) for i in args.gpu_indices)):
            parser.error('Distinct assigned GPU positions must match worker count')
        devices = [devices[i] for i in args.gpu_indices]
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
    if len(devices) < args.workers or len(set(devices)) != len(devices):
        parser.error("Distinct assigned GPUs required for every worker")
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < args.workers:
            raise RuntimeError("Not enough assigned GPUs")
        for i in range(args.workers):
            free, total = torch.cuda.mem_get_info(i)
            if free < total * args.memory_fraction + 2 * 1024 ** 3:
                raise RuntimeError(f"GPU {i} lacks free memory for the requested reservation")
    plan = {"seeds": list(seeds), "workers": args.workers,
            "active_gpus": 0 if args.prepare_only else args.workers,
            "seed_gpu_assignments": [{"seed": s, "visible_device": devices[i]}
                                     for i, s in enumerate(seeds)],
            "tokens_per_slot": args.tokens_per_slot, "updates_per_slot": args.updates_per_slot,
            "per_family": args.per_family, "probe_per_family": args.probe_per_family,
            "evaluation_batch_size": args.eval_batch_size,
            "researcher_steps_per_state": args.researcher_steps_per_state,
            "researcher_training_arms": args.researcher_training_arms,
            "exclude_failed_teaching_actions": args.exclude_failed_teaching_actions,
            "state_conditioning_diagnostic": args.state_conditioning_diagnostic,
            "teaching_contract_checks": args.teaching_contract_checks,
            "teaching_only": args.teaching_only,
            "teacher_thinking": args.teacher_thinking,
            "teacher_feedback_style": args.teacher_feedback_style,
            "teaching_attempts": args.teaching_attempts,
            "researcher_only_from": str(args.researcher_only_from.resolve()) if args.researcher_only_from else None,
            "calibrated_menu_policy": args.calibrate_menu_prior, "menu_temperature": args.menu_temperature,
            "fresh_state_fitness": True, "final_audit_used_for_selection": False,
            "paid_api_calls": 0, "official_elt_task": False}
    (root / "parallel_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    processes, handles = [], []
    script = Path(__file__).with_name("run_teaching_rsi.py")
    try:
        for i, seed in enumerate(seeds):
            output = root / f"seed_{seed}_gpu_{i}"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[i],
                   "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
            command = [sys.executable, "-u", str(script), "--model", str(args.model),
                       "--output", str(output), "--seed", str(seed),
                       "--tokens-per-slot", str(args.tokens_per_slot),
                       "--updates-per-slot", str(args.updates_per_slot), "--per-family", str(args.per_family),
                       "--probe-per-family", str(args.probe_per_family), "--batch-size", str(args.eval_batch_size),
                       "--researcher-steps-per-state", str(args.researcher_steps_per_state),
                       "--memory-fraction", str(args.memory_fraction),
                       "--max-turns", "20", "--max-tokens", "512",
                       "--teaching-attempts", str(args.teaching_attempts), "--fresh-state-fitness"]
            if args.researcher_training_arms:
                command.extend(["--researcher-training-arms", *args.researcher_training_arms])
            if args.exclude_failed_teaching_actions:
                command.append("--exclude-failed-teaching-actions")
            if args.state_conditioning_diagnostic:
                command.append("--state-conditioning-diagnostic")
            if args.teaching_contract_checks:
                command.append("--teaching-contract-checks")
            if args.teaching_only:
                command.append("--teaching-only")
            if args.teacher_thinking:
                command.append("--teacher-thinking")
            command.extend(['--teacher-feedback-style', args.teacher_feedback_style])
            if args.teacher_feedback_from:
                command.extend(['--teacher-feedback-from', str(args.teacher_feedback_from)])
            if args.researcher_only_from:
                matches = list(args.researcher_only_from.glob(f'seed_{seed}_gpu_*'))
                if len(matches) != 1:
                    raise ValueError('Unique actual cached worker directory required')
                command.extend(["--researcher-only-from", str(matches[0])])
            if args.calibrate_menu_prior:
                command.append("--calibrate-menu-prior")
            command.extend(["--menu-temperature", str(args.menu_temperature)])
            if args.prepare_only:
                command.append("--prepare-only")
            handle = (root / f"gpu_{i}_seed_{seed}.log").open("w")
            handles.append(handle)
            child = subprocess.Popen(command, env=env, stdout=handle,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(child)
            print(json.dumps({"event": "worker_started", "seed": seed, "gpu": i,
                              "pid": child.pid, "output": str(output)}), flush=True)
        codes = [child.wait() for child in processes]
    except BaseException:
        for child in processes:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in processes:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
        raise
    finally:
        for handle in handles:
            handle.close()
    (root / "worker_exit_codes.json").write_text(json.dumps(codes) + "\n")
    if args.prepare_only:
        summary = {"status": "prepared_no_model_calls" if not any(codes) else "failed",
                   "workers": args.workers, "exit_codes": codes,
                   "active_gpus": 0, "optimizer_steps": 0}
    elif args.teaching_only:
        admitted = []
        for i, seed in enumerate(seeds):
            path = root / f"seed_{seed}_gpu_{i}" / "teaching_admission.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            admitted.append(set(data) == {"A", "B", "O"} and all(
                row.get("contract_challenges_passed") == 4 for row in data.values()))
        summary = {"status": "teaching_admission_complete" if all(admitted) else "failed",
                   "workers": args.workers, "admitted_workers": sum(admitted),
                   "learner_optimizer_steps": 0, "researcher_optimizer_steps": 0,
                   "exit_codes": codes, "official_elt_rollout": False, "tinker_optimizer_steps": 0}
    else:
        summary = aggregate_runs(root, seeds)
    (root / "parallel_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0 if not any(codes) and summary["status"] in ("complete", "prepared_no_model_calls", "teaching_admission_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
